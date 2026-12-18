"""Worker helper, sent over SSH by the controller. Standard library until build."""
import base64
import ctypes.util
import hashlib
import importlib
import importlib.metadata
import io
import ipaddress
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import sysconfig
import tarfile
import time


def respond(value):
    print("AE_NODE_RESULT " + json.dumps(value, allow_nan=False), flush=True)


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def check_tree(repo, expected):
    manifest = json.loads((repo / ".ae-source.json").read_text())
    if manifest["digest"] != expected:
        raise RuntimeError("Different source identity on worker")
    for name, checksum in manifest["files"].items():
        if hashlib.sha256((repo / name).read_bytes()).hexdigest() != checksum:
            raise RuntimeError("Worker source modified: " + name)
    return manifest


def data_identity(paths):
    result = {}
    for name in paths:
        h = hashlib.sha256()
        with open(name, "rb") as f:
            for chunk in iter(lambda: f.read(8*1024*1024), b""): h.update(chunk)
        result[name] = dict(bytes=Path(name).stat().st_size, sha256=h.hexdigest())
    return result


def diagnostic(command):
    """Optional inventory must never prevent a build or a measured run."""
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return dict(code=p.returncode, stdout=p.stdout, stderr=p.stderr, available=True)
    except FileNotFoundError as exc:
        return dict(code=None, stdout="", stderr=str(exc), available=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(code=None, stdout="", stderr=str(exc), available=None)


def environment(gpu_checks=True):
    import torch
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
        torch=torch.__version__, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available() if gpu_checks else None,
        nccl_available=torch.distributed.is_nccl_available(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if gpu_checks else [],
        rdma_devices=sorted(p.name for p in Path("/sys/class/infiniband").glob("*")), packages={})
    for module in ("transformer_engine.pytorch", "apex", "pybind11", "numpy", "einops"):
        importlib.import_module(module)
    for package in ("torch", "transformer-engine", "apex", "numpy", "pybind11", "einops"):
        try: result["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: result["packages"][package] = "importable; no distribution metadata"
    for command in (["nvidia-smi"], ["nvcc", "--version"], ["rdma", "link"], ["lscpu"], ["free", "-b"]):
        result[command[0]] = diagnostic(command)
    result["meminfo"] = Path("/proc/meminfo").read_text()
    result["peer_memory_loaded"] = "nvidia_peermem" in Path("/proc/modules").read_text()
    import resource
    result["memlock"] = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return result


def validate_node(n, env, platform_name="L20", simulation=False, rdma_root=None):
    rdma_root = Path(rdma_root or "/sys/class/infiniband")
    if max(n["gpu_ids"]) >= len(env["gpu_names"]): raise RuntimeError("Requested GPU not present")
    if any(platform_name not in env["gpu_names"][i] for i in n["gpu_ids"]):
        raise RuntimeError("This machine profile requires " + platform_name + " GPUs")
    if any(set(c) - set(env["cpu_affinity"]) for c in n["cpu_sets_by_local_rank"]):
        raise RuntimeError("CPU affinity contains unavailable CPUs")
    for hca, ip in zip(n["rdma_hca_by_local_rank"], n["checkpoint_ips"]):
        base = rdma_root/hca/"ports/1"
        if not base.is_dir(): raise RuntimeError("RDMA HCA missing: " + hca)
        gid = (base/"gids"/str(n["gid_index"])).read_text().strip()
        if simulation:
            if (base/"link_layer").read_text().strip() != "InfiniBand":
                raise RuntimeError("The A800 single-host profile requires native InfiniBand HCAs")
            if not (base/"state").read_text().strip().startswith("4:"):
                raise RuntimeError("InfiniBand port is not active: " + hca)
            ipaddress.IPv6Address(gid)  # IB GIDs are not IPv4-mapped addresses.
        elif str(ipaddress.IPv6Address(gid).ipv4_mapped) != ip:
            raise RuntimeError("HCA/GID/IP mismatch: " + hca + " " + ip)


def prepare(payload):
    repo = Path(payload["repository"])
    archive = sys.stdin.buffer.read()
    if hashlib.sha256(archive).hexdigest() != payload["archive_sha256"]:
        raise RuntimeError("Source archive checksum mismatch")
    if repo.exists() and any(repo.iterdir()):
        check_tree(repo, payload["source_digest"])
    else:
        repo.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as t:
            for member in t:
                target = (repo / member.name).resolve()
                if not member.isfile() or not target.is_relative_to(repo.resolve()):
                    raise RuntimeError("Unsafe source archive member")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(t.extractfile(member).read())
        check_tree(repo, payload["source_digest"])
    env = environment()
    limiter = payload.get("nic_limiter") or {}
    if limiter.get("enabled"):
        library = Path(limiter["library"])
        env["nic_limiter"] = dict(library=str(library), sha256=hashlib.sha256(library.read_bytes()).hexdigest(), gbps=limiter["gbps"])
    if not env["cuda_available"] or not env["nccl_available"] or not env["rdma_devices"]:
        raise RuntimeError("CUDA, NCCL and RDMA devices must be usable")
    if not env["peer_memory_loaded"]:
        raise RuntimeError("Load nvidia_peermem before using this baseline's native initialization")
    for n in payload.get("nodes", [payload["node"]]):
        validate_node(n, env, payload.get("platform", "L20"), payload.get("simulation", False))
    for path in payload["data_paths"]:
        if not Path(path).is_file(): raise RuntimeError("Missing data file: " + path)
    env["data_files"] = data_identity(payload["data_paths"])
    for library in ("ibverbs", "isal", "boost_system"):
        if not ctypes.util.find_library(library): raise RuntimeError("Missing library: " + library)
    build_dir = repo / "AE/build/worker"
    build_dir.mkdir(parents=True, exist_ok=True)
    save(build_dir / "environment.json", env)
    modules = compile_extensions(repo, selected=payload["schemes"], timeout=payload.get("timeout", 1200))
    result = dict(status="built", source_digest=payload["source_digest"], environment=env,
                  modules=modules, repository=str(repo))
    save(build_dir / "result.json", result)
    respond(result)


def compile_extensions(repo, selected, timeout=1200):
    """CPU compilation/import checks, reusable before allocating GPUs."""
    repo = Path(repo)
    build_dir = repo / "AE/build/worker"
    build_dir.mkdir(parents=True, exist_ok=True)
    # Compile helpers with the selected training Python, not a PATH python3-config.
    import torch
    import pybind11
    strategies = repo / "megatron/core/dist_checkpointing/strategies"
    cxx = os.environ.get("CXX", "g++")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    include = ["-I" + sysconfig.get_path("include"), "-I" + pybind11.get_include()]
    commands = [(repo / "megatron/core/datasets", [cxx, "-O3", "-shared", "-std=c++17", "-fPIC", *include,
                 "helpers.cpp", "-o", "helpers_cpp" + suffix])]
    for scheme, setup in (("basic_ec", "setup_simple_basic_ec.py"), ("eccheck", "setup_simple.py"), ("concord", "setup_simple_concord.py")):
        if scheme not in selected: continue
        # Preload the actual torch before exposing strategies/torch.py to imports.
        code = ("import torch,os,sys,runpy; os.chdir(sys.argv[1]); "
                "sys.path=[p for p in sys.path if p and os.path.abspath(p)!=os.getcwd()]; "
                "name=sys.argv[2]; sys.argv=[name,'build_ext','--inplace']; runpy.run_path(name,run_name='__main__')")
        commands.append((repo, [sys.executable, "-c", code, str(strategies), setup]))
    if any(s.startswith("gemini") for s in selected):
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        commands.append((strategies, [cxx, "-O3", "-shared", "-std=c++17", "-fPIC", *include,
            "-I"+str(cuda/"include"), "gemini_replicas_native.cpp", "-o", "gemini_replicas_native"+suffix,
            "-L"+str(cuda/"lib64"), "-Wl,-rpath,"+str(cuda/"lib64"), "-lboost_system", "-lpthread", "-libverbs", "-lcudart"]))
    source = json.loads((repo / ".ae-source.json").read_text())
    # A complete source digest, exact commands and compiler/library versions
    # prevent a CPU-prepared build from being reused for different inputs.
    signature = dict(source_digest=source["digest"], python=sys.version, executable=sys.executable,
                     torch=torch.__version__, cuda=torch.version.cuda, commands=[argv for cwd, argv in commands],
                     compiler=diagnostic([cxx, "--version"]), nvcc=diagnostic(["nvcc", "--version"]))
    cache = build_dir / "compiled.json"
    existing = json.loads(cache.read_text()) if cache.is_file() else None
    if existing is None or existing.get("signature") != signature or any(
            not Path(name).is_file() or hashlib.sha256(Path(name).read_bytes()).hexdigest() != checksum
            for name, checksum in (existing or {}).get("outputs", {}).items()):
        for i, (cwd, argv) in enumerate(commands):
            log_path = build_dir / f"build-{i}.log"
            with log_path.open("w") as log:
                result = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            if result.returncode:
                tail = log_path.read_text(errors="replace")[-2500:]
                raise RuntimeError(f"Compilation failed (exit {result.returncode}), see {log_path}\n{tail}")
        outputs = [repo / "megatron/core/datasets" / ("helpers_cpp"+suffix)]
        outputs += [strategies / (name+suffix) for name in sorted(set(
            "gemini_replicas_native" if s.startswith("gemini") else s+"_native" for s in selected))]
        save(cache, dict(signature=signature, outputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs}))
    sys.path.insert(0, str(strategies))
    modules = ["gemini_replicas_native" if s.startswith("gemini") else s+"_native" for s in selected]
    for name in sorted(set(modules)): importlib.import_module(name)
    sys.path.insert(0, str(repo))
    importlib.import_module("megatron.core.datasets.helpers_cpp")
    return sorted(set(modules))


def verify(payload):
    check_tree(Path(payload["repository"]), payload["source_digest"])
    if payload.get("discovered_node"):
        sys.path.insert(0, str(Path(payload["repository"]) / "AE/scripts"))
        from l20_worker import topology, cache_identity
        node, interface = topology()
        if (interface != payload["network"]["socket_interface"]
                or any(payload["discovered_node"][key] != value for key, value in node.items())):
            raise RuntimeError("Worker topology changed. Run bash AE/build.sh again.")
        files = payload["indices"]["files"]
        if cache_identity(files) != files:
            raise RuntimeError("Dataset index cache changed. Run bash AE/build.sh again.")
    current = environment()
    if payload.get("discovered_node") and not current["peer_memory_loaded"]:
        raise RuntimeError("Load nvidia_peermem before starting the experiment")
    old = payload["environment"]
    if old.get("nic_limiter"):
        library = old["nic_limiter"]
        if hashlib.sha256(Path(library["library"]).read_bytes()).hexdigest() != library["sha256"]:
            raise RuntimeError("External NIC limiter changed after build")
    for key in ("python", "executable", "torch", "cuda", "packages", "gpu_names", "rdma_devices", "cpu_affinity", "nvcc"):
        if current[key] != old[key]: raise RuntimeError("Worker environment changed after build: " + key)
    if data_identity(old["data_files"]) != old["data_files"]:
        raise RuntimeError("Dataset/tokenizer changed after build")
    respond({"verified": True})


def execute(payload):
    repo = Path(payload["repository"])
    check_tree(repo, payload["source_digest"])
    out = Path(payload["output"])
    if not out.resolve().is_relative_to((repo / "AE/results").resolve()): raise RuntimeError("Output outside AE results")
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, **payload["env"])
    save(out / "command.json", dict(argv=payload["argv"], env=payload["env"]))
    with (out / "launch.log").open("wb") as log:
        process = subprocess.Popen(payload["argv"], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        start_ticks = Path(f"/proc/{process.pid}/stat").read_text().split()[21]
        save(out / "process.json", dict(pid=process.pid, start_ticks=start_ticks))
        try: code = process.wait(timeout=payload["timeout"])
        except BaseException:
            stop(dict(output=str(out)))
            process.wait(timeout=20)
            raise
    if code:
        print((out / "launch.log").read_text(errors="replace")[-6000:], file=sys.stderr)
    # fetch is separate so partial rank results are recoverable even after failure.
    save(out / "exit.json", dict(exit_code=code))
    if code: raise RuntimeError(f"torchrun exited {code}; see {out}/launch.log")
    respond(dict(status="exited", output=str(out)))


def stop(payload):
    p = Path(payload["output"]) / "process.json"
    if not p.is_file():
        respond({"stopped": False}); return
    record = json.loads(p.read_text()); pid = record["pid"]
    try:
        if Path(f"/proc/{pid}/stat").read_text().split()[21] != record["start_ticks"]:
            respond({"stopped": False}); return
        if os.getpgid(pid) != pid: raise RuntimeError("PID no longer owns its process group")
        os.killpg(pid, signal.SIGTERM)
        time.sleep(1)
        try: os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError: pass
    except (FileNotFoundError, ProcessLookupError): pass
    respond({"stopped": True})


def fetch(payload):
    out = Path(payload["output"])
    files = {}
    for p in out.glob("*"):
        if p.is_file() and (p.suffix in (".json", ".jsonl", ".log")):
            files[p.name] = p.read_text(encoding="utf-8", errors="replace")
    respond(files)


def cleanup(payload):
    root, path = Path(payload["checkpoint_root"]).resolve(), Path(payload["checkpoint"]).resolve()
    if path == root or not path.is_relative_to(root) or len(path.relative_to(root).parts) != 3:
        raise RuntimeError("Refusing checkpoint deletion outside a run/case/repeat directory")
    if path.exists(): shutil.rmtree(path)
    respond({"checkpoint_removed": str(path)})


def limiter_cleanup(payload):
    session = payload["session"]
    if len(session) != 24 or any(c not in "0123456789abcdef" for c in session):
        raise RuntimeError("Invalid limiter session")
    path = Path("/dev/shm")/("ae-nic-"+session)
    path.unlink(missing_ok=True)
    respond({"limiter_session_removed": session})


def lock(payload):
    import fcntl
    root = Path(payload["root"])
    root.mkdir(parents=True, exist_ok=True)
    # A800 cleanup already holds this directory flock while waiting for
    # the local controller to release its token and exit.
    if payload.get("local_controller"):
        return update_lock(payload, root)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        update_lock(payload, root)
    finally:
        os.close(fd)


def update_lock(payload, root):
    path = root / ".ae-cluster-lock.json"
    if payload.get("release"):
        if path.is_file() and json.loads(path.read_text())["token"] == payload["token"]:
            path.unlink()
    else:
        record = dict(token=payload["token"], run=payload["run"], created=time.time())
        if payload.get("local_controller"):
            # In local mode this helper is a direct child of the controller.
            record["pid"] = os.getppid()
            record["start_ticks"] = Path(f"/proc/{record['pid']}/stat").read_text().rsplit(")", 1)[1].split()[19]
        with path.open("x") as f:
            json.dump(record, f)
    respond({"lock": str(path), "released": bool(payload.get("release"))})


def main():
    payload = json.loads(base64.b64decode(sys.argv[1]))
    if os.name != "posix": raise RuntimeError("Workers must run Linux")
    {"prepare": prepare, "verify": verify, "execute": execute, "fetch": fetch, "stop": stop, "cleanup": cleanup,
     "limiter_cleanup": limiter_cleanup, "lock": lock}[payload["action"]](payload)


if __name__ == "__main__":
    main()
