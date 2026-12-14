"""Resolve single-host A800 GPU, CPU and network assignments for the E2E launcher."""
import copy
import os
from pathlib import Path
import sys

from common import validate


def profiles(machine, specification, gpus=None, hcas=None, cpus=None, visible=None, python=None):
    """Resolve allocation-relative GPU ordinals into actual CUDA mask tokens."""
    cluster=copy.deepcopy(machine)
    config=copy.deepcopy(specification)
    gpus=list(gpus if gpus is not None else machine.get("gpu_ordinals", [0,1,2,3]))
    hcas=list(hcas if hcas is not None else machine["rdma_hcas"])
    if len(gpus)!=4 or len(set(gpus))!=4 or min(gpus)<0:
        raise ValueError("Choose four distinct nonnegative allocation-visible GPU ordinals")
    if len(hcas)!=2: raise ValueError("Choose two InfiniBand HCAs")
    allocated=cpus
    if cpus is None: cpus=list(range(64))
    if len(cpus)<64 or len(set(cpus))!=len(cpus):
        raise ValueError("The four native coding pools need at least 64 distinct allocated logical CPUs")
    cpu_sets=machine.get("cpu_sets_by_rank") or [cpus[r*16:(r+1)*16] for r in range(4)]
    if len(cpu_sets)!=4 or {len(s) for s in cpu_sets} not in ({16}, {32}):
        raise ValueError("Use four equal 16- or 32-CPU sets")
    if allocated is not None and any(set(s)-set(allocated) for s in cpu_sets):
        raise ValueError("CPU sets exceed the current allocation. Adjust cpu_sets_by_rank or omit it to use 16 allocated CPUs per rank.")
    if visible is not None:
        tokens=[s.strip() for s in visible.split(',') if s.strip()]
        if not tokens or tokens==['-1'] or max(gpus)>=len(tokens):
            raise ValueError("GPU ordinals exceed inherited CUDA_VISIBLE_DEVICES allocation")
    else: tokens=None
    selected=[tokens[g] if tokens else str(g) for g in gpus]
    if len(set(selected))!=4:raise ValueError("Inherited GPU mask maps logical nodes to duplicate devices")
    cluster.update(execution="local", platform="A800", simulation=True, physical_nodes=1,
                   python=python or machine.get("python") or (sys.executable if os.name=="posix" else "/usr/bin/python3"))
    cluster["nodes"]=[]
    for rank,gpu in enumerate(gpus):
        cluster["nodes"].append(dict(id=rank,ssh_host="localhost",control_ip="127.0.0.1",gpu_ids=[gpu],
            cuda_visible_devices=selected[rank],
            rdma_hca_by_local_rank=[hcas[rank//2]],checkpoint_ips=["127.0.0.1"],
            gid_index=machine.get("gid_index",0),cpu_sets_by_local_rank=[cpu_sets[rank]]))
    for key in ("gpu_ordinals","rdma_hcas","gid_index","cpu_sets_by_rank"): cluster.pop(key,None)
    cluster["network"]["nccl_hca"]=list(dict.fromkeys(hcas))
    validate(cluster,config)
    return cluster,config


def resolve(args, machine, spec):
    if not args.dry_run:
        if os.name != "posix":
            raise ValueError("Execute on the Linux A800 host/container. Windows supports --dry-run.")
        # Set these before the training interpreter imports PyTorch or libibverbs.
        os.environ["RDMAV_HUGEPAGES_SAFE"] = "1"
        os.environ.setdefault("MAX_JOBS", "2")
        libraries = ["/opt/hpcx/ucx/lib", "/opt/hpcx/ucc/lib"]
        if all(Path(p).is_dir() for p in libraries):
            current = os.environ.get("LD_LIBRARY_PATH")
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(libraries + ([current] if current else []))
    cpus = None if args.dry_run else sorted(os.sched_getaffinity(0))
    visible = None if args.dry_run else os.environ.get("CUDA_VISIBLE_DEVICES")
    cluster, config = profiles(machine, spec, args.gpus, args.hcas, cpus, visible, args.python)
    if args.master_port is not None:
        cluster["master_port_base"] = args.master_port
    if not 1024 <= cluster["master_port_base"] <= 40000:
        raise ValueError("Use master port 1024..40000, leaving space for native ports")
    return cluster, config


if __name__ == "__main__":
    # Compatibility with existing direct Python and Slurm commands.
    from e2e import main
    main(["--platform", "a800", "--cluster", "AE/configs/a800-single.example.json", *sys.argv[1:]])
