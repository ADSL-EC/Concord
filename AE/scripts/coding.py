"""Figure 13: vary RS(k,m) for Concord on eight L20 nodes."""
import argparse
import re
import signal
import subprocess
import sys

import controller
import e2e
import scalability
from common import FIG13_LAYOUTS, inventory_path, read_json, repo_path, validate


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="bash AE/run_coding.sh", description=__doc__, allow_abbrev=False)
    p.add_argument("--cluster", help="L20 inventory, first eight workers of cluster16.local.json by default")
    p.add_argument("--config", default="AE/configs/scalability.example.json", help="Same GPT-14B profile as Fig. 12")
    p.add_argument("--k", type=int, help="Data blocks, used together with --m for one point")
    p.add_argument("--m", type=int, help="Parity blocks, used together with --k for one point")
    p.add_argument("--run-id", help="Default l20-fig13, or l20-fig13-kK-mM for one layout")
    p.add_argument("--repeats", type=int)
    p.add_argument("--dry-run", action="store_true", help="Print the plan without SSH or GPU access")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-checkpoints", action="store_true")
    build = p.add_mutually_exclusive_group()
    build.add_argument("--build", action="store_true")
    build.add_argument("--build-only", action="store_true")
    build.add_argument("--build-manifest")
    args = p.parse_args(argv)
    if (args.k is not None or args.m is not None) and (args.k, args.m) not in FIG13_LAYOUTS:
        p.error(f"Supply both --k and --m for one of {FIG13_LAYOUTS}, or omit both for all five.")
    args.run_id = args.run_id or ("l20-fig13" if args.k is None else f"l20-fig13-k{args.k}-m{args.m}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
        p.error("Invalid run ID")
    return args


def resolve(args):
    inventory = read_json(inventory_path(args.cluster, "cluster16", args.dry_run))
    profiles, _ = scalability.profiles(inventory, read_json(repo_path(args.config)), [8], ["concord"])
    cluster, config = profiles[0]["cluster"], profiles[0]["config"]
    if config["parallelism"]["tp"] != 8:
        raise ValueError("Figure 13 requires eight GPUs per L20 worker")
    layouts = FIG13_LAYOUTS if args.k is None else [(args.k, args.m)]
    config["name"] = "l20-fig13"
    config["experiments"] = [
        dict(id=f"k{k}-m{m}", figure="fig13", models=["14b"], operations=["save", "sw", "hw1"],
             coding_k=k, coding_m=m) for k, m in layouts]
    if args.repeats is not None:
        config["sampling"]["measured_repeats"] = args.repeats
    validate(cluster, config, real=not args.dry_run)
    return cluster, config


def main(argv=None):
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        cluster, config = resolve(args)
        if args.dry_run:
            controller.preview(cluster, config, args.run_id)
        else:
            e2e.execute(args, cluster, config)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print("AE_ERROR:", exc, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
