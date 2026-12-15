"""Run checkpoint saving and recovery on one A800 server or four L20 servers."""
import argparse
import re
import signal
import subprocess
import sys
import uuid

import controller
from common import ROOT, SCHEMES, digest, inventory_path, is_local, read_json, repo_path, select, validate, write_json


PROFILES = {
    "a800": ("a800-single", "e2e-a800-2p7b.json"),
    "l20": ("cluster", "e2e.example.json"),
}


def parse_args(argv=None):
    fig16 = "--fig16" in (sys.argv[1:] if argv is None else argv)
    name = "fig16" if fig16 else "main"
    p = argparse.ArgumentParser(prog="bash AE/run_piggyback.sh" if fig16 else "bash AE/run_e2e.sh",
        description="Figure 16: compare Concord Save and HW1 with async parity off and on." if fig16 else __doc__,
        allow_abbrev=False)
    p.add_argument("--fig16", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--platform", type=str.lower, choices=PROFILES,
                   help="a800 uses 2.7B on four GPUs. l20 uses 10B, 14B and 20B on four servers.")
    p.add_argument("--cluster", help="Override the inventory or infer the platform from this file")
    p.add_argument("--config", help="Override the platform's workload JSON")
    p.add_argument("--run-id", help=f"Name under AE/results/ (default a800-{name} or l20-{name})")
    build = p.add_mutually_exclusive_group()
    build.add_argument("--build", action="store_true", help="Build before running")
    build.add_argument("--build-only", action="store_true", help="Build without training")
    build.add_argument("--build-manifest", help="Use a previous build manifest")
    p.add_argument("--dry-run", action="store_true", help="Preview without building, SSH or GPUs")
    p.add_argument("--experiments", nargs="+", choices=("saving", "recovery") if fig16 else None)
    p.add_argument("--models", nargs="+", help="Model filter, e.g. 2.7B or 14B")
    p.add_argument("--schemes", nargs="+", choices=("concord",) if fig16 else SCHEMES)
    p.add_argument("--repeats", type=int)
    p.add_argument("--mock-data", action="store_true", help="Use synthetic inputs (already enabled in the A800 profiles)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-checkpoints", action="store_true")
    local = p.add_argument_group("A800 only")
    local.add_argument("--gpus", nargs=4, type=int, help="Ordinals within inherited CUDA_VISIBLE_DEVICES")
    local.add_argument("--hcas", nargs=2, help="Ranks 0/1 use the first adapter and 2/3 the second")
    local.add_argument("--python", help="Training Python executable")
    local.add_argument("--master-port", type=int, help="Base port for the per-scheme and per-operation port ranges")
    args = p.parse_args(argv)
    if not args.platform and not args.cluster:
        p.error("Choose --platform a800 or --platform l20, or supply --cluster")
    return args


def resolve(args):
    name = PROFILES[args.platform][0] if args.platform else None
    machine = read_json(inventory_path(args.cluster, name, args.dry_run))
    platform = machine.get("platform", "L20").lower()
    if platform not in PROFILES or (args.platform and args.platform != platform):
        raise ValueError("Inventory platform must match --platform a800 or l20")
    if is_local(machine) != (platform == "a800"):
        raise ValueError("Use local execution for A800 and an SSH inventory for L20")
    args.run_id = args.run_id or f"{platform}-{'fig16' if args.fig16 else 'main'}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id):
        raise ValueError("Invalid run ID")
    config = read_json(repo_path(args.config) if args.config else ROOT / "AE/configs" / PROFILES[platform][1])
    if platform == "a800":
        import a800_single
        machine, config = a800_single.resolve(args, machine, config)
    else:
        if any(v is not None for v in (args.gpus, args.hcas, args.python, args.master_port)):
            raise ValueError("GPU, HCA, Python and master port overrides are A800-only")
        if len(machine.get("nodes", [])) != 4:
            raise ValueError("Use a four-node L20 inventory for E2E, or run_scalability.sh for 4/8/16 nodes")
    if args.mock_data:
        config["training"]["mock_data"] = True
        config["smoke"] = True
    if args.repeats is not None:
        config["sampling"]["measured_repeats"] = args.repeats
    models = [m if m in config["models"] else m.lower().replace(".", "p") for m in args.models or []]
    if args.fig16:
        if "concord" not in config["schemes"] or config["parallelism"]["nodes"] != 4:
            raise ValueError("Figure 16 requires a four-node Concord profile")
        # Keep each model's two variants together and isolate their checkpoints.
        config["name"] = f"{platform}-fig16"
        config["schemes"] = ["concord"]
        ops = [op for exp, op in (("saving", "save"), ("recovery", "hw1"))
               if not args.experiments or exp in args.experiments]
        config["experiments"] = [
            dict(id="parity-"+mode, figure="fig16", models=[model], operations=ops, async_parity=mode)
            for model in config["models"] if not models or model in models for mode in ("off", "on")]
        config = select(config, models=models)
    else:
        config = select(config, args.experiments, models, args.schemes)
    validate(machine, config, real=not args.dry_run)
    return machine, config


def execute(args, cluster, config):
    """Keep one allocation lock across the build and all E2E phases."""
    if not args.build_only and not args.resume and (ROOT / "AE/results" / args.run_id).exists():
        raise ValueError(f"Run {args.run_id} exists. Use --resume or choose a new --run-id.")
    resolved = ROOT / "AE/build/e2e-profiles" / digest(dict(cluster=cluster, config=config))[:16]
    cluster_path, config_path = resolved / "cluster.local.json", resolved / "experiment.local.json"
    write_json(cluster_path, cluster)
    write_json(config_path, config)
    params = argparse.Namespace(cluster=str(cluster_path), config=str(config_path), dry_run=False)
    token = uuid.uuid4().hex
    controller.acquire(cluster, token, args.run_id)
    try:
        manifest = args.build_manifest
        if args.build or args.build_only:
            manifest = str(controller.build(params))
        if not args.build_only:
            controller.run(argparse.Namespace(**vars(params), run_id=args.run_id, experiments=None,
                models=None, schemes=None, build_manifest=manifest, resume=args.resume,
                keep_checkpoints=args.keep_checkpoints, lock_token=token))
    finally:
        controller.release(cluster, token)


def main(argv=None):
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        cluster, config = resolve(args)
        if args.dry_run:
            controller.preview(cluster, config, args.run_id)
            return
        execute(args, cluster, config)
    except (ValueError, RuntimeError, FileNotFoundError, subprocess.SubprocessError) as exc:
        print("AE_ERROR:", exc, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
