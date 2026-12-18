"""Figure 12: run L20 scalability experiments on 4, 8 and 16 nodes."""
import argparse
import copy
from pathlib import Path
import re
import signal
import subprocess
import uuid

from common import ROOT, SCHEMES, cases, digest, is_local, job, read_json, repo_path, validate, write_json
import controller
import l20
from report import report


SCALES = (4, 8, 16)


def profiles(inventory, specification, sizes, schemes=None):
    if inventory.get("platform", "L20") != "L20" or is_local(inventory):
        raise ValueError("Scalability requires an L20 cluster. Use run_e2e.sh --platform a800 for single-host simulation.")
    available = len(inventory["nodes"])
    if sizes is None:
        sizes = [n for n in SCALES if n <= available]
        if not sizes:
            raise ValueError("Scalability requires at least 4 configured workers")
    if not sizes or len(set(sizes)) != len(sizes) or set(sizes).difference(SCALES):
        raise ValueError("Choose distinct node counts from 4, 8, 16")
    sizes = sorted(sizes)
    if available < max(sizes):
        raise ValueError(f"Requested {max(sizes)} nodes but only {available} are configured. "
                         "Choose a smaller --nodes selection or pass a larger --cluster inventory.")
    if [n["id"] for n in inventory["nodes"]] != list(range(len(inventory["nodes"]))):
        raise ValueError("Inventory node IDs must be ordered from zero")
    model = copy.deepcopy(specification["model"])
    result = []
    for count in sizes:
        cluster = copy.deepcopy(inventory)
        cluster["nodes"] = cluster["nodes"][:count]
        config = copy.deepcopy(specification["experiment_template"])
        config["models"] = {"14b": model}
        config["parallelism"].update(nodes=count, pp=count)
        if schemes:
            if set(schemes) - set(config["schemes"]): raise ValueError("Unknown scheme selection")
            config["schemes"] = list(schemes)
        validate(cluster, config)
        result.append(dict(nodes=count, cluster=cluster, config=config))
    return result, model


def run(args):
    if args.build and args.build_manifest:
        raise ValueError("Choose --build or --build-manifest, not both")
    inventory = l20.inventory(args)
    spec = read_json(repo_path(args.config))
    plans, model = profiles(inventory, spec, args.nodes, args.schemes)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,73}", args.run_id): raise ValueError("Invalid parent run ID")
    source, _ = controller.snapshot()
    if args.dry_run:
        import json
        print(json.dumps(dict(kind="scalability", platform="L20", model=model, run_id=args.run_id,
            source_digest=source["digest"], ssh_executed=False, gpu_executed=False,
            scales=[dict(nodes=p["nodes"], parallelism=p["config"]["parallelism"],
                         cases=cases(p["config"]), workflow=controller.execution_plan(p["config"], cases(p["config"])),
                         example=job(p["cluster"], p["config"], cases(p["config"])[0], p["cluster"]["nodes"][0],
                                     inventory["repository"]+"/"+source["digest"][:16],
                                     args.run_id+f"-n{p['nodes']}", 1, "save", inventory.get("master_port_base",26000)))
                    for p in plans]), indent=2)); return
    for p in plans: validate(p["cluster"], p["config"], real=True)
    print("SCALE_PLAN", *(p["nodes"] for p in plans), flush=True)
    directory = ROOT/"AE/results"/args.run_id
    identity = digest(dict(source=source["digest"], plans=plans))
    if directory.exists():
        if not args.resume: raise ValueError("Parent run already exists; use --resume or a new ID")
        state = read_json(directory/"manifest.json")
        if state["identity"] != identity: raise ValueError("Cannot resume with a different scale/model/configuration")
    else:
        directory.mkdir(parents=True)
        state = dict(kind="scalability", platform="L20", status="pending", identity=identity,
                     source=source, model=model, children=[])
        for p in plans:
            child_id = args.run_id+f"-n{p['nodes']}"
            state["children"].append(dict(nodes=p["nodes"], run_id=child_id,
                run_dir=str(ROOT/"AE/results"/child_id), status="pending"))
        write_json(directory/"manifest.json", state)
    for p in plans:
        write_json(directory/"resolved"/f"cluster-n{p['nodes']}.json", p["cluster"])
        write_json(directory/"resolved"/f"experiment-n{p['nodes']}.json", p["config"])
    maximum = plans[-1]
    if args.build:
        build_manifest = controller.build(argparse.Namespace(cluster=str(directory/"resolved"/f"cluster-n{maximum['nodes']}.json"),
            config=str(directory/"resolved"/f"experiment-n{maximum['nodes']}.json"), dry_run=False))
    else:
        build_manifest = repo_path(args.build_manifest) if args.build_manifest else repo_path(read_json(ROOT/"AE/build/latest.json")["manifest"])
    built = read_json(build_manifest)
    if (built["status"] != "built" or built["source"]["digest"] != source["digest"]
            or not controller.compatible_cluster(built["cluster"], maximum["cluster"])):
        raise ValueError("Build must cover the maximum selected inventory; use --build or --build-manifest")
    token = uuid.uuid4().hex
    controller.acquire(maximum["cluster"], token, args.run_id)
    try:
        controller.mark_running(directory, state, token)
        for p, child in zip(plans, state["children"]):
            if child["status"] == "completed": continue
            child["status"] = "running"
            write_json(directory/"manifest.json", state)
            print("SCALE_START", p["nodes"], child["run_id"], flush=True)
            child_path = Path(child["run_dir"])
            controller.run(argparse.Namespace(
                cluster=str(directory/"resolved"/f"cluster-n{p['nodes']}.json"),
                config=str(directory/"resolved"/f"experiment-n{p['nodes']}.json"),
                run_id=child["run_id"], dry_run=False, experiments=None, models=None, schemes=None,
                build_manifest=str(build_manifest), resume=args.resume and child_path.exists(),
                keep_checkpoints=args.keep_checkpoints, lock_token=token))
            child["status"] = "completed"
            write_json(directory/"manifest.json", state)
            report(directory)
            print("SCALE_COMPLETE", p["nodes"], child["run_id"], flush=True)
        state["status"] = "completed"
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        for child in state["children"]:
            if child["status"] == "running": child["status"] = "failed"
        raise
    finally:
        write_json(directory/"manifest.json", state)
        controller.release(maximum["cluster"], token)
        report(directory)
    print("SCALABILITY_COMPLETE", directory, flush=True)


def main():
    parser = argparse.ArgumentParser(prog="bash AE/run_scalability.sh", description=__doc__)
    parser.add_argument("--cluster", help="Manual L20 inventory instead of the shared L20 build")
    parser.add_argument("--config", default=str(ROOT/"AE/configs/scalability.example.json"))
    parser.add_argument("--nodes", nargs="+", type=int, choices=SCALES,
                        help="Select sizes, e.g. --nodes 8 or --nodes 4 8. "
                             "Default: all supported sizes that fit the configured inventory.")
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES)
    parser.add_argument("--run-id", default="l20-scale", help="Name under AE/results/ (default l20-scale)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--build", action="store_true", help="Build before running (discover all workers with AE/hosts.txt)")
    parser.add_argument("--build-manifest")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try: run(args)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print("SCALABILITY_ERROR:", exc, file=__import__("sys").stderr); raise SystemExit(1)


if __name__ == "__main__": main()
