"""Stop selected AE runs, archive logs and remove their checkpoints."""
import argparse
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
import uuid

from common import ROOT, digest, inventory_path, is_local, read_json
from cleanup_worker import alive, process_stat, safe_path, send, stop_workers, valid_id

DEFAULT_RUNS = ("a800-main", "a800-fig16")


def stop_controller(lock, results, dry_run, remaining_workers):
    run = valid_id(lock["run"])
    manifest = read_json(safe_path(results, run, "manifest.json"))
    pid = int(lock["pid"])
    proc = Path(f"/proc/{pid}")
    argv = (proc/"cmdline").read_bytes().decode(errors="replace").split("\0")
    scripts = results.parent/"scripts"
    allowed = {scripts/name for name in ("e2e.py", "controller.py", "a800_single.py", "scalability.py", "coding.py")}
    if (pid in (os.getpid(), os.getppid()) or not lock.get("token")
            or lock["token"] != manifest.get("lock_token")
            or not any((proc/"cwd"/arg).resolve() in allowed for arg in argv[1:] if arg.endswith(".py"))):
        raise RuntimeError("Cannot verify the AE controller for " + run)
    print(f"Stop controller for {run} (PID {pid})", flush=True)
    if dry_run:
        return
    # E2E handles SIGTERM by cancelling the current phase and releasing its lock.
    send(lock, signal.SIGTERM)
    started = time.monotonic()
    checked = False
    while alive(lock):
        elapsed = time.monotonic() - started
        if elapsed >= 45:
            raise RuntimeError("Controller did not exit. No results or checkpoints were removed.")
        # A rank can start after the controller's stop request but before
        # process.json is written. Recheck while it waits for launchers.
        if elapsed >= 5 and not checked:
            checked = True
            remaining_workers()
        time.sleep(.2)


@contextlib.contextmanager
def guard(repo, runs, results, dry_run, plan):
    """Use the same exclusive lock as E2E. Keep a stale lock until checks pass."""
    import fcntl
    path = safe_path(repo, ".ae-cluster-lock.json")
    fd = os.open(repo, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stale = False
        if path.exists():
            lock = read_json(path)
            if lock.get("run") not in runs or not {"pid", "start_ticks"} <= lock.keys():
                raise RuntimeError("AE lock belongs to another or unverified run")
            if alive(lock):
                def remaining_workers():
                    if path.is_file() and read_json(path) == lock:
                        stop_workers(plan()[-1], False)
                stop_controller(lock, results, dry_run, remaining_workers)
            stale = path.exists()
            if stale and read_json(path) != lock:
                raise RuntimeError("Another run acquired the AE lock during cleanup")
        if stale and not dry_run:
            print("Stale controller lock:", lock["run"])
        elif not dry_run:
            lock = dict(run=runs[0], token=uuid.uuid4().hex, pid=os.getpid(),
                        start_ticks=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
            with path.open("x") as f:
                json.dump(lock, f)
        success = False
        try:
            yield
            success = True
        finally:
            if not dry_run and (success or not stale) and path.is_file() and read_json(path) == lock:
                path.unlink()
    finally:
        os.close(fd)


def plan_run(results, repo, checkpoint_root, name, shm, outputs):
    run = safe_path(results, valid_id(name))
    if not run.exists():
        print("No results for", name)
        return [], set(), set()
    manifest = read_json(safe_path(run, "manifest.json"))
    cluster = manifest["cluster"]
    if (manifest.get("platform") != "A800" or not is_local(cluster) or not manifest.get("simulation")
            or Path(cluster["repository"]) != repo or Path(cluster["checkpoint_root"]) != checkpoint_root):
        raise ValueError(f"Inventory does not match this local A800 run: {name}")
    source = manifest["source"]["digest"]
    if not re.fullmatch("[0-9a-f]{64}", source):
        raise ValueError("Invalid source digest")
    worker = safe_path(repo, source[:16], "AE", "results", name)
    archives = [run]
    if worker.is_dir():
        archives.append(worker)
        for record in worker.glob("*/*/*/node*/process.json"):
            outputs.add(safe_path(worker, record.parent.relative_to(worker)))
    checkpoints, sessions = set(), set()
    groups = manifest.get("workloads", {})

    def checkpoint(group, raw):
        if not raw:
            return
        path = Path(raw)
        if (group not in groups or not re.fullmatch("generation-[0-9a-f]{8}", path.name)
                or path != safe_path(checkpoint_root, name, valid_id(group), path.name)):
            raise ValueError(f"Unrecognized checkpoint for {name}: {path}")
        if path.exists():
            if not path.is_dir() or path.is_mount():
                raise ValueError(f"Unsafe checkpoint directory: {path}")
            checkpoints.add(path)

    for group, info in groups.items():
        checkpoint(group, info.get("checkpoint"))
    # Include earlier attempts that a retry superseded in the manifest.
    for jobs in (run/"raw").glob("*/*/jobs.json"):
        for job in read_json(jobs).values():
            output = Path(job["output"])
            if not output.is_relative_to(worker) or ".." in output.parts:
                raise ValueError(f"Worker directory mismatch for {name}")
            checkpoint(jobs.parent.parent.name, job.get("checkpoint"))
            session = job["env"].get("NIC_PARTITION_SESSION")
            if session:
                meta = json.loads(job["env"]["AE_JOB"])
                attempt = jobs.parent.name.rsplit("-", 1)[-1]
                if session != digest([name, meta["case"]["id"], meta["phase"], attempt])[:24]:
                    raise ValueError("Limiter session does not match the run")
                path = safe_path(shm, "ae-nic-"+session)
                if path.is_file():
                    sessions.add(path)
    return archives, checkpoints, sessions


def cleanup(machine, runs, dry_run=False, results=None, shm=Path("/dev/shm")):
    if not is_local(machine) or machine.get("platform") != "A800" or not machine.get("simulation"):
        raise ValueError("Only local A800 experiments are supported")
    results = results or ROOT/"AE/results"
    repo = safe_path(Path(machine["repository"]))
    checkpoints = safe_path(Path(machine["checkpoint_root"]))
    if any(p == Path(p.anchor) for p in (repo, checkpoints)):
        raise ValueError("Root directories are not allowed")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+uuid.uuid4().hex[:6]
    def plan():
        moves, deletes, sessions = [], set(), set()
        outputs = set()
        for name in runs:
            archives, paths, files = plan_run(results, repo, checkpoints, name, shm, outputs)
            moves.extend(archives)
            deletes.update(paths)
            sessions.update(files)
        figures = safe_path(results, "a800-figures")
        if moves and set(runs).intersection(DEFAULT_RUNS) and figures.is_dir():
            moves.append(figures)
        pairs = [(src, safe_path(src.parent, "archive", stamp, src.name)) for src in moves]
        for src, dst in pairs:
            if dst.exists() or src.is_mount():
                raise ValueError(f"Unsafe archive destination or mount: {src}")
        return pairs, deletes, sessions, outputs

    # Check every requested run before signalling anyone. A controller can
    # finish its current phase while exiting, so refresh the plan afterwards.
    initial = plan()
    with guard(repo, runs, results, dry_run, plan):
        pairs, deletes, sessions, outputs = initial if dry_run else plan()
        stop_workers(outputs, dry_run)
        for src, dst in pairs:
            print("Archive", src, "->", dst)
        for path in sorted(deletes | sessions):
            print("Remove", path)
        if dry_run:
            print("DRY_RUN: no changes")
            return
        for path in sorted(deletes):
            shutil.rmtree(path)
        for path in sorted(sessions):
            path.unlink(missing_ok=True)
        # Move controller manifests last so an interrupted cleanup can be retried.
        for src, dst in sorted(pairs, key=lambda pair: pair[0].parent == results and pair[0].name in runs):
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
        print("CLEANUP_COMPLETE", *runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-id", help="One run, e.g. a800-main, l20-fig16 or l20-scale")
    target.add_argument("--all", action="store_true", help="Default runs for the selected platform")
    parser.add_argument("--platform", type=str.lower, choices=("a800", "l20"), default="a800")
    parser.add_argument("--cluster", help="Same inventory as the original run")
    parser.add_argument("--scale-cluster", help="L20 scalability inventory for --all")
    parser.add_argument("--dry-run", action="store_true", help="Show changes without making them")
    args = parser.parse_args()
    try:
        if not sys.platform.startswith("linux"):
            raise RuntimeError("Run cleanup on the original Linux controller")
        if args.platform == "l20":
            import cleanup_l20
            cleanup_l20.cleanup(args)
            return
        if args.scale_cluster:
            raise ValueError("--scale-cluster is for L20 only")
        machine = read_json(inventory_path(args.cluster, "a800-single", False))
        cleanup(machine, DEFAULT_RUNS if args.all else [valid_id(args.run_id)], args.dry_run)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print("AE_ERROR:", exc, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
