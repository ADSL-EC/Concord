"""Discover a fixed L20 worker set once for Figures 12 and 13."""
import hashlib
import json
from pathlib import Path
import re
import uuid

import controller
from common import ROOT, cases, inventory_path, is_local, job, read_json, repo_path, validate


def candidates(path):
    if not path.is_file():
        raise ValueError(f"Create {path} with one private IP or SSH alias per line, then run bash AE/build.sh")
    hosts = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        host = line.split("#", 1)[0].strip()
        if not host:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", host) or host in hosts:
            raise ValueError(f"Invalid or duplicate SSH target in {path}: {host}")
        hosts.append(host)
    if len(hosts) < 4:
        raise ValueError(f"List at least four distinct SSH targets in {path}")
    return hosts


def discover(template, hosts, paths):
    from scalability import SCALES
    targets = [dict(id=i, ssh_host=host) for i, host in enumerate(hosts)]
    results = controller.parallel(dict(template, nodes=targets),
                                  {t["id"]: dict(action="probe", paths=paths) for t in targets})
    ready, offline, seen, addresses = [], [], set(), set()
    for t in targets:
        result = results[str(t["id"])]
        host = t["ssh_host"]
        if "offline" in result:
            print("L20_OFFLINE", host, result["offline"], flush=True)
            offline.append(host)
            continue
        ips = set(result["node"]["checkpoint_ips"])
        if result["boot"] in seen or ips & addresses:
            raise ValueError(f"Duplicate machine or RDMA address for {host}")
        seen.add(result["boot"])
        addresses.update(ips)
        ready.append((host, result))
    scales = [s for s in SCALES if s <= len(ready)]
    if not scales:
        raise ValueError(f"Only {len(ready)} reachable workers. Figure 12 needs at least four.")
    selected = ready[:scales[-1]]
    unused = [host for host, _ in ready[scales[-1]:]]
    nodes, missing = [], {}
    for i, (host, result) in enumerate(selected):
        node = dict(result["node"], id=i, ssh_host=host)
        hcas = sorted(set(node["rdma_hca_by_local_rank"]))
        current = dict(template["network"], socket_interface=result["interface"], nccl_hca=hcas)
        if i == 0:
            network = current
        elif current != network:
            raise ValueError(f"Inconsistent NCCL interface or eRDMA device names on {host}")
        nodes.append(node)
        missing[i] = result["missing"]
        print(f"node{i}", host, node["control_ip"], node["rdma_hca_by_local_rank"][::4],
              node["checkpoint_ips"][::4], flush=True)
    if unused:
        print("L20_UNUSED", *unused, flush=True)
    print("L20_SCALES", *scales, "FIG13", "available" if len(nodes) >= 8 else "needs 8 nodes", flush=True)
    return (dict(template, nodes=nodes, network=network), missing,
            dict(hosts=hosts, offline=offline, unused=unused, scales=scales))


def sync_data(cluster, missing, paths):
    for path in paths:
        workers = [n for n in cluster["nodes"] if path in missing[n["id"]]]
        if not workers:
            continue
        source = Path(path)
        if not source.is_file() and path in (cluster["data"]["vocab_file"], cluster["data"]["merge_file"]):
            source = ROOT / "pre-tests/gpt2/data" / source.name
        if source.stat().st_size > 64 * 1024 * 1024:
            raise ValueError(f"Pre-stage large dataset file {path} on all workers")
        content = source.read_bytes()
        action = dict(action="install_data", path=path, sha256=hashlib.sha256(content).hexdigest())
        controller.parallel(dict(cluster, nodes=workers), {n["id"]: action for n in workers}, content)


def index_spec(cluster, config):
    # Use the exact training flags, including the longer in-process recovery budget.
    examples = cases(config)
    counts, spec = set(), None
    for operation, phase in (("save", "save"), ("save", "prepare"), ("sw", "measure")):
        case = next((c for c in examples if c["operation"] == operation), None)
        if case is None:
            raise ValueError("The shared L20 build requires Save and SW in the experiment profile")
        argv = job(cluster, config, case, cluster["nodes"][0], "/repo", "cache", 1, phase, 26000)["argv"]
        keys = ("data-path", "split", "seed", "seq-length", "vocab-file", "merge-file")
        current = {key: argv[argv.index("--" + key) + 1] for key in keys}
        if spec and spec != current:
            raise ValueError("Expected the same dataset flags for all phases")
        spec = current
        counts.add(int(argv[argv.index("--train-iters") + 1]) * int(argv[argv.index("--global-batch-size") + 1]))
    return dict(spec, counts=sorted(counts))


def prepare_indices(cluster, config, repos):
    spec = index_spec(cluster, config)
    actions = {n["id"]: dict(action="indices", repository=repos[str(n["id"])], spec=spec, timeout=300)
               for n in cluster["nodes"]}
    results = controller.parallel(cluster, actions)
    if any(files != results["0"] for files in results.values()):
        raise RuntimeError("GPTDataset indices differ between workers")
    print("L20_CACHE_VERIFIED", len(results), "workers", spec["counts"], flush=True)
    return dict(spec=spec, files=results["0"])


def build(hosts_path, dry_run=False, template_path=None):
    from scalability import profiles
    hosts = candidates(hosts_path)
    if dry_run:
        print(json.dumps(dict(action="discover", hosts=hosts, ssh_executed=False, gpu_executed=False), indent=2))
        return
    template = read_json(template_path or ROOT / "AE/configs/cluster16.example.json")
    if is_local(template) or template.get("platform") != "L20":
        raise ValueError("Host discovery needs a distributed L20 template")
    data = template["data"]
    paths = [data["vocab_file"], data["merge_file"]] + [data["preprocessed_prefix"] + ext for ext in (".bin", ".idx")]
    cluster, missing, info = discover(template, hosts, paths)
    info["hosts_file"] = str(hosts_path)
    spec = read_json(ROOT / "AE/configs/scalability.example.json")
    plans, _ = profiles(cluster, spec, [len(cluster["nodes"])])
    config = plans[0]["config"]
    validate(cluster, config, real=True)
    token = uuid.uuid4().hex
    controller.acquire(cluster, token, "l20-build")
    try:
        sync_data(cluster, missing, paths)
        return controller.build_cluster(cluster, config, False, discovery=info)
    finally:
        controller.release(cluster, token)


def inventory(args):
    """Pin both the inventory and compiled modules to the same successful build."""
    if args.cluster:
        return read_json(repo_path(args.cluster))
    default = ROOT / "AE/hosts.txt"
    pointer = ROOT / "AE/build/l20.json"
    rebuild = args.build or getattr(args, "build_only", False)
    if rebuild and default.is_file() and not args.dry_run:
        if not getattr(args, "build_only", False) and not args.resume and (ROOT / "AE/results" / args.run_id).exists():
            raise ValueError(f"Run {args.run_id} exists. Use --resume or choose a new --run-id.")
        args.build_manifest = str(build(default))
        args.build = False
    elif not args.build_manifest and pointer.is_file() and (not rebuild or args.dry_run):
        args.build_manifest = read_json(pointer)["manifest"]
        discovery = read_json(repo_path(args.build_manifest))["discovery"]
        if candidates(Path(discovery["hosts_file"])) != discovery["hosts"]:
            raise ValueError("SSH target list changed. Run bash AE/build.sh again.")
    if args.build_manifest:
        built = read_json(repo_path(args.build_manifest))
        if built["status"] != "built":
            raise ValueError("Incomplete L20 build. Run bash AE/build.sh again.")
        return built["cluster"]
    if default.is_file():
        raise ValueError("Run bash AE/build.sh first to discover the L20 workers.")
    return read_json(inventory_path(None, "cluster16", args.dry_run))
