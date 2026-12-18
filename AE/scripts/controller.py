"""SSH orchestration, immutable source deployment, resumable E2E cases."""
import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import time
import uuid

from common import (ROOT, SCHEMES, cases, digest, is_local, job, physical_workers, read_json,
                    repo_path, select, training_case, validate, workload_groups, write_json)
from timing import apply_training_mean, needs_training, training_mean


def snapshot():
    tracked = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT).decode().split("\0")
    names = {n for n in tracked if n.startswith("megatron/") or n in ("pretrain_gpt.py", "setup.py", "pyproject.toml")}
    for p in (ROOT / "AE").rglob("*"):
        if not p.is_file(): continue
        name = p.relative_to(ROOT).as_posix()
        if any(x in p.relative_to(ROOT / "AE").parts for x in ("build", "results", "__pycache__")) or name.endswith((".local.json", "/hosts.txt")):
            continue
        names.add(name)
    data = {name: (ROOT / name).read_bytes() for name in sorted(names) if (ROOT/name).is_file()}
    hashes = {name: hashlib.sha256(b).hexdigest() for name, b in data.items()}
    identity = digest(hashes)
    source = dict(digest=identity, files=hashes,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    data[".ae-source.json"] = json.dumps(source).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as t:
        for name, b in data.items():
            item = tarfile.TarInfo(name); item.size = len(b); item.mode = 0o644
            t.addfile(item, io.BytesIO(b))
    return source, stream.getvalue()


def remote(cluster, node, action, stdin=None):
    script = "cleanup_worker.py" if action["action"] == "cleanup_run" else "node.py"
    if action["action"] in ("probe", "install_data", "indices"):
        script = "l20_worker.py"
    worker = (ROOT / "AE/scripts" / script).read_text(encoding="utf-8")
    payload = base64.b64encode(json.dumps(action).encode()).decode()
    command = shlex.join([cluster["python"], "-c", worker, payload])
    if is_local(cluster):
        argv = [cluster["python"], "-c", worker, payload]
    else:
        if node["ssh_host"].startswith("-") or any(c.isspace() for c in node["ssh_host"]): raise ValueError("Invalid SSH host")
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
                node["ssh_host"], command]
    p = subprocess.run(argv, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=action.get("timeout", 90) + 90)
    if p.returncode:
        error = p.stderr.decode(errors="replace")[-8000:]
        if action["action"] == "probe" and p.returncode == 255 and re.search(
                r"Connection (?:timed out|refused)|No route to host|Network is unreachable", error, re.I):
            return {"offline": error.strip()}
        raise RuntimeError(f"node{node['id']} ({node.get('ssh_host', 'local')}) {action['action']}: " + error)
    lines = p.stdout.decode("utf-8").splitlines()
    results = [line[len("AE_NODE_RESULT "):] for line in lines if line.startswith("AE_NODE_RESULT ")]
    if len(results) != 1: raise RuntimeError("Worker did not return one structured response")
    return json.loads(results[0])


def parallel(cluster, actions, stdin=None):
    values, errors = {}, []
    if is_local(cluster):
        # Read-only verification and shared-path cleanup are identical for the
        # logical nodes. Execute each distinct physical action once.
        canonical, aliases = {}, {}
        for n in cluster["nodes"]:
            key = digest(actions[n["id"]])
            if key not in canonical: canonical[key] = n
            aliases[str(n["id"])] = key
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(canonical)) as pool:
            work = {pool.submit(remote, cluster, n, actions[n["id"]], stdin): key for key,n in canonical.items()}
            results = {}
            for f in concurrent.futures.as_completed(work):
                try: results[work[f]] = f.result()
                except Exception as exc: errors.append(str(exc))
        if errors: raise RuntimeError("\n".join(errors))
        return {node_id:results[key] for node_id,key in aliases.items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cluster["nodes"])) as pool:
        work = {pool.submit(remote, cluster, n, actions[n["id"]], stdin): n["id"] for n in cluster["nodes"]}
        for f in concurrent.futures.as_completed(work):
            i = work[f]
            try: values[str(i)] = f.result()
            except Exception as exc: errors.append(str(exc))
    if errors: raise RuntimeError("\n".join(errors))
    return values


def build(args):
    cluster = read_json(repo_path(args.cluster)); config = read_json(repo_path(args.config))
    return build_cluster(cluster, config, args.dry_run)


def build_cluster(cluster, config, dry_run, discovery=None):
    validate(cluster, config, real=not dry_run)
    source, archive = snapshot()
    repos = {str(n["id"]): cluster["repository"].rstrip("/") + "/" + source["digest"][:16] for n in cluster["nodes"]}
    if dry_run:
        print(json.dumps(dict(action="build", source_digest=source["digest"], repositories=repos,
                              schemes=config["schemes"], ssh_executed=False), indent=2)); return
    build_id = time.strftime("%Y%m%dT%H%M%S") + "-" + source["digest"][:8]
    directory = ROOT / "AE/build" / build_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "source.tar.gz").write_bytes(archive)
    data = cluster["data"]
    paths = [data["vocab_file"], data["merge_file"]]
    if not config["training"].get("mock_data"):
        paths += [data["preprocessed_prefix"] + suffix for suffix in (".bin", ".idx")]
    actions = {n["id"]: dict(action="prepare", repository=repos[str(n["id"])],
        source_digest=source["digest"], archive_sha256=hashlib.sha256(archive).hexdigest(),
        node=n, data_paths=paths, schemes=config["schemes"], platform=cluster.get("platform", "L20"),
        simulation=bool(cluster.get("simulation")), nic_limiter=cluster.get("nic_limiter"), timeout=1800) for n in cluster["nodes"]}
    if is_local(cluster):
        action = dict(actions[cluster["nodes"][0]["id"]], nodes=cluster["nodes"])
        actions = {n["id"]:action for n in cluster["nodes"]}
    manifest = dict(status="building", cluster=cluster, source=source, repositories=repos)
    if discovery:
        manifest["discovery"] = discovery
        write_json(directory / "cluster.local.json", cluster)
    write_json(directory / "manifest.json", manifest)
    try:
        manifest["workers"] = parallel(cluster, actions, archive)
        datasets = [w["environment"]["data_files"] for w in manifest["workers"].values()]
        if any(data != datasets[0] for data in datasets[1:]):
            raise RuntimeError("Dataset/tokenizer checksums differ between workers")
        if discovery:
            from l20 import prepare_indices
            manifest["indices"] = prepare_indices(cluster, config, repos)
        manifest["status"] = "built"
    except Exception as exc:
        manifest.update(status="failed", error=str(exc)); raise
    finally:
        for n in physical_workers(cluster):
            try:
                files = remote(cluster, n, dict(action="fetch", output=repos[str(n["id"])] + "/AE/build/worker"))
                for name, content in files.items():
                    if Path(name).name != name: continue
                    path = directory / f"node{n['id']}" / name
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(content, encoding="utf-8")
            except Exception as exc:
                print("BUILD_LOG_COLLECTION_WARNING", str(exc), file=sys.stderr)
        write_json(directory / "manifest.json", manifest)
    write_json(ROOT / "AE/build/latest.json", {"manifest": str(directory / "manifest.json")})
    if discovery:
        write_json(ROOT / "AE/build/l20.json", {"manifest": str(directory / "manifest.json")})
    print("BUILD_COMPLETE", directory / "manifest.json")
    return directory / "manifest.json"


def aggregate(records, world, case, repeat):
    if len(records) != world or {r["rank"] for r in records} != set(range(world)):
        raise ValueError("Missing or duplicate rank results")
    phase = {"train": "train", "save": "save"}.get(case["operation"], "measure")
    if any(r["status"] != "completed" or r["case"] != case["id"] or r["repeat"] != repeat
           or r["world"] != world or r["phase"] != phase for r in records):
        raise ValueError("Invalid rank status or case identity")
    required = {"train": ["training_s"], "save": ["save_ready_s", "iteration_with_save_s"],
                "measure": ["next_iteration_s", "recovery_s"]}[phase]
    fig16 = case.get("figure") == "fig16"
    affected_metrics = {"recovery_s", "recovery_to_first_layer_s"}
    if fig16 and case["operation"] == "hw1":
        affected_metrics.add("next_iteration_s")
    if fig16 and case["operation"] == "save":
        required.append("next_iteration_s")
    result = {}
    for metric in sorted({k for r in records for k in r["metrics"]}):
        owners = [r for r in records if metric in r["metrics"] and r["metrics"][metric] is not None
                  and (metric not in affected_metrics or r["affected"])]
        values = [r["metrics"][metric] for r in owners]
        import math
        if any(not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0 for v in values): raise ValueError("Invalid timing value")
        if values: result[metric] = max(values)
    for metric in required:
        affected_only = metric in affected_metrics
        owners = [r for r in records if not affected_only or r["affected"]]
        if not owners or any(r["metrics"].get(metric) is None for r in owners): raise ValueError("Missing metric: " + metric)
    return result


def aggregate_cycles(records, world, case, count):
    """Align in-process cycles by index, then take rank maxima per cycle."""
    if len(records) != world or {r["rank"] for r in records} != set(range(world)):
        raise ValueError("Missing or duplicate rank results")
    for r in records:
        if r.get("schema") != 2 or r["case"] != case["id"] or r["status"] != "completed":
            raise ValueError("Invalid cycle result identity/status")
        if [s["repeat"] for s in r["samples"]] != list(range(1, count+1)):
            raise ValueError("Missing or duplicate cycle samples")
    return [aggregate([dict(r, repeat=i, metrics=r["samples"][i-1]["metrics"]) for r in records], world, case, i)
            for i in range(1, count+1)]


def controller_host():
    return dict(host=os.uname().nodename, boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                namespace=os.readlink("/proc/self/ns/pid"))


def mark_running(directory, state, token):
    state.update(status="running", lock_token=token)
    if sys.platform.startswith("linux"):
        state["controller"] = dict(**controller_host(), pid=os.getpid(),
                                   start_ticks=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    write_json(directory/"manifest.json", state)


def acquire(cluster, token, run):
    acquired = []
    try:
        for n in physical_workers(cluster):
            remote(cluster, n, dict(action="lock", root=cluster["repository"], token=token, run=run,
                                    local_controller=is_local(cluster)))
            acquired.append(n)
    except BaseException:
        release(cluster, token, acquired)
        raise


def release(cluster, token, nodes=None):
    for n in physical_workers(cluster) if nodes is None else nodes:
        try: remote(cluster, n, dict(action="lock", root=cluster["repository"], token=token, release=True,
                                     local_controller=is_local(cluster)))
        except Exception as exc: print("LOCK_RELEASE_WARNING", str(exc), file=sys.stderr)


def execute_phase(cluster, payloads, directory):
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "jobs.json", payloads)
    errors = []

    def cancel_phase():
        # A serial SSH stop on 16 workers can exceed the cleanup timeout.
        try:
            parallel(cluster, {n["id"]: dict(action="stop", output=payloads[str(n["id"])]["output"])
                               for n in cluster["nodes"]})
        except Exception as exc:
            print("STOP_WARNING", exc, file=sys.stderr)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(cluster["nodes"]))
    try:
        futures = {pool.submit(remote, cluster, n, dict(payloads[str(n["id"])], action="execute")): n for n in cluster["nodes"]}
        for f in concurrent.futures.as_completed(futures):
            try: f.result()
            except Exception as exc:
                errors.append(str(exc))
                cancel_phase()
    except BaseException:
        cancel_phase()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        session = next(iter(payloads.values()))["env"].get("NIC_PARTITION_SESSION")
        if session:
            for n in physical_workers(cluster):
                try: remote(cluster, n, dict(action="limiter_cleanup", session=session))
                except Exception as exc: errors.append("NIC limiter cleanup: "+str(exc))
    records = []
    limiter_stats = []
    for n in cluster["nodes"]:
        try:
            files = remote(cluster, n, dict(action="fetch", output=payloads[str(n["id"])]["output"]))
            for name, content in files.items():
                if Path(name).name != name: raise RuntimeError("Unsafe collected filename")
                target = directory / f"node{n['id']}" / name
                target.parent.mkdir(exist_ok=True)
                target.write_text(content, encoding="utf-8")
                if name.startswith("result-rank-"): records.append(json.loads(content))
                if name.startswith("nic-limit-rank-"): limiter_stats.append(json.loads(content))
        except Exception as exc: errors.append(str(exc))
    if errors: raise RuntimeError("\n".join(errors))
    if session:
        metadata = json.loads(next(iter(payloads.values()))["env"]["AE_JOB"])
        case = metadata["case"]
        network_expected = case["operation"] != "sw" or case["scheme"] in ("basic_ec", "eccheck")
        if any(s["unknown_peers"] for s in limiter_stats): raise RuntimeError("NIC limiter peer matching failed")
        if network_expected and not sum(s["limited_bytes"] for s in limiter_stats):
            raise RuntimeError("NIC limiter intercepted no checkpoint bytes; refusing unpaced result")
    return records


def compatible_cluster(built, requested):
    """A single build of the full inventory may serve ordered worker subsets."""
    return ({k: v for k, v in built.items() if k != "nodes"} ==
            {k: v for k, v in requested.items() if k != "nodes"}
            and requested["nodes"] == built["nodes"][:len(requested["nodes"])])


def execution_plan(config, selected):
    plans = []
    for group in workload_groups(selected):
        saving = any(c["operation"] == "save" for c in group["cases"])
        plans.append(dict(id=group["id"], phases=["save" if saving else "prepare"]+
                          [c["operation"] for c in group["cases"] if c["operation"] != "save"],
                          measured_cycles=config["sampling"]["measured_repeats"],
                          checkpoint_generations=1, cleanup_after_all_operations=True))
    return plans


def baseline_models(selected):
    return list(dict.fromkeys(c["model"] for c in selected if needs_training(c)))


def execute_workloads(state, args, cluster, config, built, source, directory):
    count = config["sampling"]["measured_repeats"]
    world = config["parallelism"]["nodes"]*config["parallelism"]["gpus_per_node"]
    state.setdefault("workloads", {})
    models = baseline_models(state["cases"])
    if models:
        baselines = state.setdefault("training_baselines", {m: dict(status="pending") for m in models})

    def execute(case, phase, key, workload):
        attempt = uuid.uuid4().hex[:8]
        raw = directory/"raw"/key/f"{phase}-{case['operation']}-{attempt}"
        payloads = {str(n["id"]): dict(job(cluster, config, case, n, built["repositories"][str(n["id"])],
            args.run_id, 1, phase, cluster.get("master_port_base", 26000), attempt,
            checkpoint=workload.get("checkpoint")), source_digest=source["digest"]) for n in cluster["nodes"]}
        state["active_jobs"] = payloads
        workload["status"] = "running" if phase == "train" else phase+"-"+case["operation"]
        write_json(directory/"manifest.json", state)
        print("POINT_START", case["id"], phase, "cycles=", count if phase != "prepare" else 0, flush=True)
        records = execute_phase(cluster, payloads, raw)
        return records, raw, attempt

    for case in state["cases"]:
        if case["unsupported"]: case["status"] = "unsupported"
    for model in models:
        baseline = baselines[model]
        if baseline["status"] == "completed":
            training_mean(baseline, count)
            continue
        case = training_case(model)
        baseline.clear()
        try:
            records, raw, attempt = execute(case, "train", case["id"], baseline)
            samples = aggregate_cycles(records, world, case, count)
            baseline.update(status="completed", directory=str(raw), attempt=attempt,
                            samples_s=[s["training_s"] for s in samples])
            baseline["mean_s"] = training_mean(baseline, count)
            write_json(directory/"manifest.json", state)
            print("TRAINING_COMPLETE", model, "mean_s=", baseline["mean_s"], flush=True)
        except BaseException as exc:
            baseline.update(status="failed", error=str(exc))
            state["status"] = "failed"
            write_json(directory/"manifest.json", state)
            raise

    for group in workload_groups(state["cases"]):
        group_cases = group["cases"]
        if all(c["status"] == "completed" for c in group_cases):
            # Resume may reach a group whose last result was saved just before cleanup.
            previous = state["workloads"].get(group["id"])
            if previous and previous.get("checkpoint_ready") and not args.keep_checkpoints:
                parallel(cluster, {n["id"]: dict(action="cleanup", checkpoint_root=cluster["checkpoint_root"],
                    checkpoint=previous["checkpoint"]) for n in cluster["nodes"]})
                previous.update(checkpoint_ready=False, status="cleaned")
                write_json(directory/"manifest.json", state)
            continue
        workload = state["workloads"].setdefault(group["id"], dict(status="pending", checkpoint_ready=False))

        def store(case, values, raw, attempt):
            values = [apply_training_mean(case, metrics, state) for metrics in values]
            case["repeats"] = [dict(repeat=i, attempt=attempt, status="completed", directory=str(raw),
                                    metrics=metrics, checks="native-training-and-optimizer-step")
                               for i, metrics in enumerate(values, 1)]
            from timing import PROTOCOL
            if all(r.get("timing_protocol") == PROTOCOL for r in records):
                for repeat in case["repeats"]: repeat["timing_protocol"] = PROTOCOL
            case["status"] = "completed"
            write_json(directory/"manifest.json", state)
            from report import report
            report(directory, plots=False)
            print("CASE_COMPLETE", case["id"], json.dumps(values), flush=True)

        active = None
        try:
            if not workload["checkpoint_ready"]:
                pending_saves = [c for c in group_cases if c["operation"] == "save" and c["status"] != "completed"]
                active = pending_saves[0] if pending_saves else dict(group_cases[0],
                    id="checkpoint-"+group["id"], operation="save", failed_node_ids=[], failed_node_count=0)
                workload["checkpoint"] = f"{cluster['checkpoint_root']}/{args.run_id}/{group['id']}/generation-{uuid.uuid4().hex[:8]}"
                phase = "save" if pending_saves else "prepare"
                if pending_saves: active["status"] = "running"
                records, raw, attempt = execute(active, phase, group["id"], workload)
                if phase == "save":
                    values = aggregate_cycles(records, world, active, count)
                    workload.update(checkpoint_ready=True, status="checkpoint-ready")
                    for c in pending_saves: store(c, values, raw, attempt)
                elif (len(records) != world or {r["rank"] for r in records} != set(range(world))
                      or any(r["status"] != "completed" or r["phase"] != "prepare" for r in records)):
                    raise ValueError("Incomplete checkpoint preparation")
                workload.update(checkpoint_ready=True, status="checkpoint-ready")
                write_json(directory/"manifest.json", state)
            for case in group_cases:
                if case["operation"] == "save" or case["status"] == "completed": continue
                active = case
                case["status"] = "running"
                records, raw, attempt = execute(case, "measure", group["id"], workload)
                store(case, aggregate_cycles(records, world, case, count), raw, attempt)
            if not args.keep_checkpoints:
                parallel(cluster, {n["id"]: dict(action="cleanup", checkpoint_root=cluster["checkpoint_root"],
                    checkpoint=workload["checkpoint"]) for n in cluster["nodes"]})
                workload.update(checkpoint_ready=False, status="cleaned")
            else: workload["status"] = "retained"
            write_json(directory/"manifest.json", state)
        except BaseException as exc:
            if active is not None and active in group_cases and active["status"] != "completed":
                active.update(status="failed", error=str(exc))
                active["repeats"].append(dict(repeat=1, attempt="failed-job", status="failed", error=str(exc)))
            workload.update(status="failed", error=str(exc))
            state["status"] = "failed"
            write_json(directory/"manifest.json", state)
            raise


def preview(cluster, config, run_id):
    source, _ = snapshot()
    repo = cluster["repository"].rstrip("/") + "/" + source["digest"][:16]
    selected = cases(config)
    case = next((c for c in selected if not c["unsupported"]), None)
    jobs = []
    if case:
        phase = "save" if case["operation"] == "save" else "prepare"
        nodes = cluster["nodes"] if is_local(cluster) else cluster["nodes"][:1]
        jobs = [job(cluster, config, case, n, repo, run_id, 1, phase,
                    cluster.get("master_port_base", 26000)) for n in nodes]
    plan = dict(platform=cluster.get("platform", "L20"), simulation=bool(cluster.get("simulation")),
                run_id=run_id, results=f"AE/results/{run_id}", physical_nodes=len(physical_workers(cluster)),
                logical_nodes=len(cluster["nodes"]), source_digest=source["digest"], cases=selected,
                measured_repeats=config["sampling"]["measured_repeats"], workflow=execution_plan(config, selected),
                ssh_executed=False, gpu_executed=False, example=jobs[0] if jobs else None)
    plan["training_baselines"] = [dict(model=m, **config["sampling"],
        argv=job(cluster, config, training_case(m), cluster["nodes"][0], repo, run_id,
                 1, "train", cluster.get("master_port_base", 26000))["argv"]) for m in baseline_models(selected)]
    if is_local(cluster):
        plan.update(cluster=cluster, config=config, jobs=jobs)
    if selected and selected[0]["figure"] == "fig16":
        plan["parity_comparison"] = []
        for c in selected:
            phase = "save" if c["operation"] == "save" else "measure"
            command = job(cluster, config, c, cluster["nodes"][0], repo, run_id, 1, phase,
                          cluster.get("master_port_base", 26000))
            flags = [f for f in command["argv"] if f.startswith("--concord-async")
                     or f == "--concord-recovery-async-parity"]
            plan["parity_comparison"].append(dict(id=c["id"], async_parity=c["async_parity"],
                                                   operation=c["operation"], flags=flags))
    print(json.dumps(plan, indent=2))


def run(args):
    cluster, config = read_json(repo_path(args.cluster)), select(read_json(repo_path(args.config)), args.experiments, args.models, args.schemes)
    validate(cluster, config, real=not args.dry_run)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id): raise ValueError("Invalid run ID")
    if args.dry_run:
        return preview(cluster, config, args.run_id)
    source, _ = snapshot()
    selected = cases(config)
    manifest_path = args.build_manifest or read_json(ROOT/"AE/build/latest.json")["manifest"]
    built = read_json(repo_path(manifest_path))
    if built["status"] != "built" or built["source"]["digest"] != source["digest"] or not compatible_cluster(built["cluster"], cluster):
        raise ValueError("Source or cluster differs from build manifest; rebuild first")
    for w in built["workers"].values():
        expected_modules = {"gemini_replicas_native" if s.startswith("gemini") else s+"_native" for s in config["schemes"]}
        if expected_modules - set(w["modules"]): raise ValueError("Selected native module was not built")
    directory = ROOT/"AE/results"/args.run_id
    identity = digest(dict(cluster=cluster, config=config, source=source["digest"]))
    if directory.exists():
        if not args.resume: raise ValueError("Run exists; select --resume or a new run ID")
        state = read_json(directory/"manifest.json")
        if state["identity"] != identity: raise ValueError("Cannot resume with different code/configuration")
    else:
        directory.mkdir(parents=True)
        state = dict(schema=2, identity=identity, platform=cluster.get("platform", "L20"),
                     simulation=bool(cluster.get("simulation")), physical_nodes=cluster.get("physical_nodes",len(cluster["nodes"])), smoke=config.get("smoke", False),
                     source=source, cluster=cluster, config=config, cases=[dict(c, status="pending", repeats=[]) for c in selected])
        write_json(directory/"manifest.json", state)
    inherited_lock = getattr(args, "lock_token", None)
    token = inherited_lock or uuid.uuid4().hex
    if not inherited_lock: acquire(cluster, token, args.run_id)
    try:
        mark_running(directory, state, token)
        indices = built.get("indices")
        if indices:
            from l20 import index_spec, prepare_indices
            if index_spec(cluster, config) != indices["spec"]:
                indices = prepare_indices(cluster, config, built["repositories"])
        parallel(cluster, {n["id"]: dict(action="verify", repository=built["repositories"][str(n["id"])],
            source_digest=source["digest"], environment=built["workers"][str(n["id"])]["environment"],
            discovered_node=n if built.get("discovery") else None, network=cluster["network"],
            indices=indices, timeout=600) for n in cluster["nodes"]})
        execute_workloads(state, args, cluster, config, built, source, directory)
        state["status"] = "completed"
    except BaseException:
        if state["status"] != "failed": state["status"] = "interrupted"
        raise
    finally:
        state.pop("active_jobs", None)
        write_json(directory/"manifest.json", state)
        if not inherited_lock: release(cluster, token)
        from report import report
        report(directory, plots=False)
    print("RUN_COMPLETE", directory)


def status(args):
    state = read_json(repo_path(args.run_dir)/"manifest.json")
    if state.get("kind") == "scalability":
        print("Scalability:", state["status"])
        for child in state["children"]:
            path = repo_path(child["run_dir"])/"manifest.json"
            if path.is_file(): status(argparse.Namespace(run_dir=child["run_dir"]))
            else: print(child["nodes"], child["status"])
        return
    print("Run:", args.run_dir, "Status:", state.get("status"), "Platform:", state["platform"])
    for model, baseline in state.get("training_baselines", {}).items():
        print("train-"+model, baseline["status"], "mean_s=", baseline.get("mean_s", "-"))
    for c in state["cases"]:
        done = sum(r["status"] == "completed" for r in c["repeats"])
        print(c["id"], c["status"], f"{done}/{state['config']['sampling']['measured_repeats']}")


def stop(args):
    state = read_json(repo_path(args.run_dir)/"manifest.json")
    if state.get("kind") == "scalability":
        for child in state["children"]:
            if (repo_path(child["run_dir"])/"manifest.json").is_file():
                stop(argparse.Namespace(run_dir=child["run_dir"]))
        return
    for n in state["cluster"]["nodes"]:
        payload = state.get("active_jobs", {}).get(str(n["id"]))
        if payload: remote(state["cluster"], n, dict(action="stop", output=payload["output"]))
    # The controller normally releases locks in its finally block. Explicit stop
    # only stops the owned workers; never unlock a still-running controller.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "run"):
        p = sub.add_parser(name)
        source = p.add_mutually_exclusive_group(required=name == "run")
        source.add_argument("--cluster", help="Use a manually configured inventory")
        if name == "build":
            source.add_argument("--hosts", help="Discover L20 workers from this file (default AE/hosts.txt)")
            p.add_argument("--template", help="Override cluster16.example.json paths and network settings")
        p.add_argument("--config", default=str(ROOT/"AE/configs/e2e.example.json") if name == "run" else None)
        p.add_argument("--dry-run", action="store_true")
        if name == "run":
            p.add_argument("--run-id", required=True)
            p.add_argument("--build-manifest")
            p.add_argument("--experiments", nargs="+")
            p.add_argument("--models", nargs="+")
            p.add_argument("--schemes", nargs="+", choices=SCHEMES)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--keep-checkpoints", action="store_true")
    for name in ("status", "stop"):
        p = sub.add_parser(name); p.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        if args.command == "build":
            if not args.cluster:
                if args.config:
                    parser.error("--config requires --cluster")
                import l20
                return l20.build(repo_path(args.hosts or "AE/hosts.txt"), args.dry_run,
                                 repo_path(args.template) if args.template else None)
            if args.template:
                parser.error("--template is for host discovery only")
            args.config = args.config or str(ROOT/"AE/configs/e2e.example.json")
        {"build": build, "run": run, "status": status, "stop": stop}[args.command](args)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print("AE_ERROR:", exc, file=sys.stderr); raise SystemExit(1)


if __name__ == "__main__": main()
