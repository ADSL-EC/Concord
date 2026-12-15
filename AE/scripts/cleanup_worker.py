"""Local and SSH worker cleanup. Sent as standalone source by controller.remote."""
import base64
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time


def safe_path(base, *parts):
    path = base.joinpath(*parts)
    if not path.is_absolute() or path.resolve() != path or not path.is_relative_to(base):
        raise ValueError(f"Unsafe path or symlink: {path}")
    return path


def valid_id(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name) or name in ("archive", "a800-figures", "l20-figures"):
        raise ValueError("Invalid experiment name")
    return name


def process_stat(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] in ("Z", "X"):
        return None
    return dict(pid=pid, start_ticks=fields[19], group=int(fields[2]), session=int(fields[3]))


def alive(record):
    pid = int(record["pid"])
    if pid < 2:
        raise RuntimeError("Invalid process record")
    proc = process_stat(pid)
    return proc is not None and proc["start_ticks"] == str(record["start_ticks"])


def send(record, sig):
    """Pin the PID before checking the start time, including during escalation."""
    pid = int(record["pid"])
    if pid in (1, os.getpid(), os.getppid()) or pid < 2:
        raise RuntimeError("Refusing to signal cleanup or its parent")
    try:
        fd = os.pidfd_open(pid)
        try:
            if alive(record):
                signal.pidfd_send_signal(fd, sig)
        finally:
            os.close(fd)
    except ProcessLookupError:
        pass


def workers(outputs):
    """Find torchrun and surviving ranks using the exact per-attempt output."""
    leaders = {}
    for out in outputs:
        path = safe_path(out, "process.json")
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        pid = int(record["pid"])
        proc = process_stat(pid)
        if proc and proc["start_ticks"] == str(record["start_ticks"]):
            if pid in (os.getpid(), os.getppid()) or proc["group"] != pid or proc["session"] != pid:
                raise RuntimeError(f"Worker still running with unverified group: {pid}")
            leaders[pid] = out
        elif not proc:
            # The launcher may have died before its ranks.
            leaders.setdefault(pid, out)
    if not outputs:
        return []
    logs = {str(out/"launch.log"): out for out in outputs}
    found = []
    for directory in Path("/proc").glob("[0-9]*"):
        pid = int(directory.name)
        proc = process_stat(pid)
        if not proc:
            continue
        out = leaders.get(proc["session"])
        try:
            # Some elastic workers start a separate session but keep the log.
            if not out:
                try:
                    out = logs.get(os.readlink(directory/"fd/1"))
                except PermissionError:
                    continue
            if not out:
                continue
            env = (directory/"environ").read_bytes().split(b"\0")
            meta = next((json.loads(v[7:]) for v in env if v.startswith(b"AE_JOB=")), {})
            if not isinstance(meta, dict) or meta.get("output") != str(out):
                if alive(proc):
                    raise RuntimeError(f"Worker ownership mismatch for PID {pid}")
                continue
            found.append(proc)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def stop_workers(outputs, dry_run):
    targets = workers(outputs)
    if not targets:
        return
    print("Stop remaining training processes:", [p["pid"] for p in targets], flush=True)
    if dry_run:
        return
    for sig, timeout in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        for record in targets:
            send(record, sig)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(.2)
            targets = workers(outputs)
            if not targets:
                return
    raise RuntimeError("Training processes did not exit. Results and checkpoints were left in place.")


def worker_paths(repo, spec, stamp):
    name = valid_id(spec["name"])
    if not re.fullmatch("[0-9a-f]{64}", spec["source"]):
        raise ValueError("Invalid source digest")
    run = safe_path(repo, spec["source"][:16], "AE", "results", name)
    destination = safe_path(run.parent, "archive", valid_id(stamp), name)
    if run.exists() and (not run.is_dir() or run.is_mount() or destination.exists()):
        raise ValueError(f"Unsafe worker archive: {run}")
    # Include launchers interrupted between opening launch.log and recording PID.
    outputs = {safe_path(run, p.relative_to(run)) for p in run.glob("*/*/*/node*") if p.is_dir()}
    root = safe_path(Path(spec["checkpoint_root"]))
    if root == Path("/"):
        raise ValueError("Invalid checkpoint root")
    checkpoints = set()
    for group, leaf in spec["generations"]:
        if not re.fullmatch("generation-[0-9a-f]{8}", leaf):
            raise ValueError("Invalid checkpoint generation")
        path = safe_path(root, name, valid_id(group), leaf)
        if path.exists():
            if not path.is_dir() or path.is_mount():
                raise ValueError(f"Unsafe checkpoint directory: {path}")
            checkpoints.add(path)
    return run, destination, outputs, checkpoints


def cleanup_node(payload):
    import fcntl
    repo = safe_path(Path(payload["root"]))
    if repo == Path("/"):
        raise ValueError("Invalid worker repository")
    # Serialize lock creation/release and each cleanup phase. A new owner
    # between phases makes the next check fail before any further changes.
    fd = os.open(repo, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock = safe_path(repo, ".ae-cluster-lock.json")
        owner = None
        if lock.exists():
            record = json.loads(lock.read_text())
            owner = record["run"]
            if not record.get("token") or payload["owners"].get(owner) != record["token"]:
                raise RuntimeError("Worker lock belongs to another or unverified run")
        moves, outputs, deletes = [], set(), set()
        for spec in payload["runs"]:
            run, dst, paths, checkpoints = worker_paths(repo, spec, payload["stamp"])
            if run.exists():
                moves.append((run, dst))
            outputs.update(paths)
            deletes.update(checkpoints)
        phase = payload["phase"]
        running = workers(outputs)
        if phase == "stop":
            stop_workers(outputs, False)
        elif phase == "archive":
            if running:
                raise RuntimeError("Training still active. Retry cleanup.")
            for path in sorted(deletes):
                shutil.rmtree(path)
            for src, dst in moves:
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
            if owner:
                lock.unlink()
        elif phase != "preview":
            raise ValueError("Unknown cleanup phase")
        return dict(lock=owner, pids=[p["pid"] for p in running],
                    archives=[str(src) for src, _ in moves], checkpoints=sorted(map(str, deletes)))
    finally:
        os.close(fd)


if __name__ == "__main__":
    request = json.loads(base64.b64decode(sys.argv[1]))
    print("AE_NODE_RESULT " + json.dumps(cleanup_node(request)))
