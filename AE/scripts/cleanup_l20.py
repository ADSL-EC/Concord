"""Reset L20 experiments from the original controller using their trusted inventories."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import uuid

import controller
from cleanup import stop_controller
from cleanup_worker import alive, safe_path, valid_id
from common import ROOT, inventory_path, is_local, read_json

DEFAULT_RUNS = ("l20-main", "l20-fig16", "l20-scale", "l20-fig13")


def worker_spec(directory, state):
    """Send names only. Workers reconstruct every path under their configured roots."""
    name = directory.name
    source = state["source"]["digest"]
    if not re.fullmatch("[a-f0-9]{64}", source):
        raise ValueError("Invalid source digest")
    cluster = state["cluster"]
    worker = Path(cluster["repository"])/source[:16]/"AE/results"/name
    root = Path(cluster["checkpoint_root"])
    groups = state.get("workloads", {})
    generations = set()

    def add(group, raw):
        if not raw:
            return
        path = Path(raw)
        if (group not in groups or not re.fullmatch("generation-[0-9a-f]{8}", path.name)
                or path != root/name/valid_id(group)/path.name):
            raise ValueError(f"Unrecognized checkpoint for {name}: {path}")
        generations.add((group, path.name))

    for group, entry in groups.items():
        add(group, entry.get("checkpoint"))
    for jobs in safe_path(directory, "raw").glob("*/*/jobs.json"):
        for job in read_json(safe_path(directory, jobs.relative_to(directory))).values():
            output = Path(job["output"])
            if not output.is_relative_to(worker) or ".." in output.parts:
                raise ValueError(f"Worker directory mismatch for {name}")
            add(jobs.parent.parent.name, job.get("checkpoint"))
    return dict(name=name, source=source, checkpoint_root=str(root), generations=sorted(generations))


def members(directory, state, inventory):
    """The scale parent owns the largest prefix, even if only n4 started."""
    if state.get("kind") != "scalability":
        count = 8 if state.get("config", {}).get("name") == "l20-fig13" else 4
        if count == 8:
            inventory = dict(inventory, nodes=inventory["nodes"][:count])
        if len(inventory["nodes"]) != count or state["cluster"] != inventory:
            raise ValueError(f"Inventory mismatch for {directory.name}")
        return inventory, [(directory, state)]
    items, sizes = [], set()
    for child in state["children"]:
        n = child["nodes"]
        if n not in (4, 8, 16) or n in sizes or child["run_id"] != f"{directory.name}-n{n}":
            raise ValueError("Invalid scalability child")
        sizes.add(n)
        cluster = read_json(safe_path(directory, "resolved", f"cluster-n{n}.json"))
        if len(cluster["nodes"]) != n or not controller.compatible_cluster(inventory, cluster):
            raise ValueError(f"Inventory mismatch for {child['run_id']}")
        path = safe_path(directory.parent, valid_id(child["run_id"]))
        if path.exists():
            if child.get("status") == "pending":
                raise ValueError(f"Unstarted scale child already exists: {path.name}")
            child_state = read_json(safe_path(path, "manifest.json"))
            if (child_state["cluster"] != cluster or child_state.get("platform") != "L20"
                    or child_state["source"]["digest"] != state["source"]["digest"]):
                raise ValueError(f"Unexpected scalability child {path.name}")
            items.append((path, child_state))
    return dict(inventory, nodes=inventory["nodes"][:max(sizes)]), items


def plan(args, results, names, stamp):
    targets, owners, moves = {}, {}, []
    for name in names:
        path = safe_path(results, valid_id(name))
        if not path.exists():
            continue
        match = re.fullmatch(r"(.+)-n(4|8|16)", name)
        if match:
            parent = safe_path(results, match[1], "manifest.json")
            if parent.exists() and read_json(parent).get("kind") == "scalability":
                raise ValueError("Clean the scalability parent with --run-id " + match[1])
        state = read_json(safe_path(path, "manifest.json"))
        scale = state.get("kind") == "scalability"
        if scale or state.get("config", {}).get("name") == "l20-fig13":
            explicit = args.scale_cluster or (args.cluster if not args.all else None)
            inventory = read_json(inventory_path(explicit, "cluster16", False))
        else:
            inventory = read_json(inventory_path(args.cluster, "cluster", False))
        if (state.get("platform") != "L20" or inventory.get("platform", "L20") != "L20"
                or is_local(inventory) or inventory.get("simulation")):
            raise ValueError(f"Expected an L20 SSH inventory for {name}")
        cluster, items = members(path, state, inventory)
        owners[name] = state
        specs = [(len(s["cluster"]["nodes"]), worker_spec(d, s)) for d, s in items]
        nodes = cluster["nodes"]
        if (len({n["ssh_host"] for n in nodes}) != len(nodes)
                or [n["id"] for n in nodes] != list(range(len(nodes)))):
            raise ValueError("Expected distinct SSH workers ordered from zero")
        for node in nodes:
            key = (node["ssh_host"], cluster["repository"])
            target = targets.setdefault(key, dict(python=cluster["python"], root=cluster["repository"],
                                                  owners={}, runs=[]))
            target["owners"][name] = state.get("lock_token")
            target["runs"].extend(spec for count, spec in specs if node["id"] < count)
        moves.extend(d for d, _ in items)
        if scale:
            moves.append(path)

    figures = safe_path(results, "l20-figures")
    if owners.keys() & set(DEFAULT_RUNS[:2]) and figures.is_dir():
        moves.insert(0, figures)
    pairs = [(src, safe_path(results, "archive", stamp, src.name)) for src in moves]
    for src, dst in pairs:
        if dst.exists() or src.is_mount() or not src.is_dir():
            raise ValueError(f"Unsafe archive destination or mount: {src}")
    return targets, owners, pairs


def dispatch(targets, phase, stamp):
    batches = {}
    for (host, _), target in targets.items():
        batch = batches.setdefault(target["python"], [])
        batch.append((host, target))
    locked = set()
    for python, batch in batches.items():
        nodes = [dict(id=i, ssh_host=host) for i, (host, _) in enumerate(batch)]
        actions = {i: dict(target, action="cleanup_run", phase=phase, stamp=stamp)
                   for i, (_, target) in enumerate(batch)}
        responses = controller.parallel(dict(python=python, nodes=nodes), actions)
        for i, (host, _) in enumerate(batch):
            result = responses[str(i)]
            if result["lock"]:
                locked.add(result["lock"])
            if phase == "preview":
                print(host, "PIDs", result["pids"], "archive", result["archives"],
                      "remove", result["checkpoints"], "lock", result["lock"], flush=True)
    return locked


def active_controllers(owners, locked):
    local = controller.controller_host()
    for name, state in owners.items():
        record = state.get("controller")
        active = name in locked or state.get("status") == "running"
        if not record or any(record.get(k) != v for k, v in local.items()):
            if active:
                raise RuntimeError("Cannot verify controller for " + name + ". Check the original host and lock.")
            continue
        if alive(record):
            if name not in locked:
                raise RuntimeError("Live controller without a matching worker lock: " + name)
            yield dict(record, run=name, token=state["lock_token"])


def cleanup(args):
    import fcntl
    results = safe_path(ROOT, "AE", "results")
    names = DEFAULT_RUNS if args.all else (valid_id(args.run_id),)
    if not results.exists():
        print("No L20 results")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+uuid.uuid4().hex[:6]
    fd = os.open(results, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        targets, owners, pairs = plan(args, results, names, stamp)
        if not targets:
            print("No results for", *names)
            return
        locked = dispatch(targets, "preview", stamp)
        controllers = list(active_controllers(owners, locked))
        for record in controllers:
            stop_controller(record, results, args.dry_run, lambda: dispatch(targets, "stop", stamp))
        if not args.dry_run:
            # Refresh generations and scale children after any in-flight phase exits.
            refreshed, current, pairs = plan(args, results, names, stamp)
            if ({k: v.get("lock_token") for k, v in current.items()} !=
                    {k: v.get("lock_token") for k, v in owners.items()} or refreshed.keys() != targets.keys()):
                raise RuntimeError("Runs changed during cleanup. Recheck before retrying.")
            dispatch(refreshed, "stop", stamp)
            dispatch(refreshed, "archive", stamp)
        for src, dst in pairs:
            print("Archive", src, "->", dst)
            if not args.dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
        print("DRY_RUN: no changes" if args.dry_run else "CLEANUP_COMPLETE", *owners)
    finally:
        os.close(fd)
