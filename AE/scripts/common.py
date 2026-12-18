"""Configuration and command generation; no CUDA imports or remote side effects."""
import copy
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMES = ("gemini2", "gemini3", "basic_ec", "eccheck", "concord")
FIG13_LAYOUTS = ((2, 2), (4, 2), (6, 2), (2, 3), (2, 4))
PREFIXES = ("GEMINI_REPLICAS", "BASIC_EC", "ECCHECK", "CONCORD")


def is_local(cluster):
    return cluster.get("execution", "ssh") == "local"


def physical_workers(cluster):
    return cluster["nodes"][:1] if is_local(cluster) else cluster["nodes"]


def repo_path(path):
    """CLI relative paths always belong to the repository, not the caller CWD."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def inventory_path(path, name, dry_run):
    """Explicit paths win. Only an offline preview may fall back to an example."""
    if path:
        return repo_path(path)
    pointer = ROOT / "AE/build/l20.json"
    if name == "cluster16" and pointer.is_file():
        return repo_path(read_json(pointer)["manifest"]).with_name("cluster.local.json")
    configs = ROOT / "AE/configs"
    local = configs / f"{name}.local.json"
    if local.is_file():
        return local
    if dry_run:
        return configs / f"{name}.example.json"
    raise ValueError(f"Configure AE/configs/{local.name} from {name}.example.json or pass --cluster")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate(cluster, config, real=False):
    nodes, p, t = cluster["nodes"], config["parallelism"], config["training"]
    names = list(config["models"]) + [e["id"] for e in config["experiments"]]
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}", n) for n in names):
        raise ValueError("Model and experiment IDs must be simple path components")
    count = p["nodes"]
    if count not in (4, 8, 16) or len(nodes) != count or [n["id"] for n in nodes] != list(range(count)):
        raise ValueError("Require 4, 8 or 16 workers with ordered physical node IDs")
    g = p["gpus_per_node"]
    if any(len(n["gpu_ids"]) != g or len(set(n["gpu_ids"])) != g for n in nodes):
        raise ValueError("GPU IDs must be unique within each node and match gpus_per_node")
    if is_local(cluster):
        if (cluster.get("platform") != "A800" or not cluster.get("simulation")
                or cluster.get("physical_nodes") != 1 or count != 4 or g != 1):
            raise ValueError("Local A800 simulation requires four logical nodes, one GPU each, on one host")
        all_gpus = [n["gpu_ids"][0] for n in nodes]
        if len(set(all_gpus)) != count:
            raise ValueError("Single-host logical nodes must use distinct GPUs")
        all_cpus = [cpu for n in nodes for cpus in n.get("cpu_sets_by_local_rank", []) for cpu in cpus]
        if len(set(all_cpus)) != len(all_cpus):
            raise ValueError("Single-host logical nodes require disjoint CPU sets")
    if p["dp"] != 1 or count * g != p["tp"] * p["pp"]:
        raise ValueError("Expected DP1 and world = TP * PP")
    if p["pp"] != count or p["tp"] != g:
        raise ValueError("Place one uniform pipeline stage on each physical node")
    if not is_local(cluster) and len({n["ssh_host"] for n in nodes}) != count:
        raise ValueError("Every worker must have a different SSH host")
    if t["precision"] not in ("fp16", "bf16") or t["global_batch_size"] % t["micro_batch_size"]:
        raise ValueError("Invalid precision or batch size")
    if config["sampling"]["measured_repeats"] < 2 or config["sampling"]["warmup_iterations"] < 0:
        raise ValueError("Require >=2 measured cycles and nonnegative warmup")
    if config["sampling"]["measured_repeats"] > 31:
        raise ValueError("95% Student-t table supports at most 31 repetitions")
    for name, model in config["models"].items():
        if model["hidden_size"] % model["attention_heads"] or model["attention_heads"] % p["tp"] or model["layers"] % p["pp"]:
            raise ValueError("Invalid model/parallelism divisibility: " + name)
    if not config["schemes"] or set(config["schemes"]) - set(SCHEMES):
        raise ValueError("Unknown or empty scheme selection")
    for experiment in config["experiments"]:
        if set(experiment["models"]) - set(config["models"]) or set(experiment["operations"]) - {"save", "sw", "hw1", "hw2"}:
            raise ValueError("Unknown model or operation")
    if cluster.get("transport") != "verbs":
        raise ValueError("This submission-baseline runner implements verbs/eRDMA only")
    limiter = cluster.get("nic_limiter", {})
    if limiter.get("enabled"):
        import math
        if not is_local(cluster) or count != 4 or not limiter.get("library", "").startswith("/"):
            raise ValueError("NIC limiter requires the four-rank local A800 profile and an absolute external library path")
        if not math.isfinite(limiter.get("gbps", 0)) or limiter.get("gbps", 0) <= 0:
            raise ValueError("NIC limiter bandwidth must be positive")
    for key in config.get("native_environment", {}):
        if not key.startswith(("CONCORD_", "ECCHECK_", "BASIC_EC_", "GEMINI_", "MEGATRON_HUGE")):
            raise ValueError("native_environment cannot override deployment or AE control variables")
    if real:
        from pathlib import PurePosixPath
        for key in ("repository", "checkpoint_root"):
            path = PurePosixPath(cluster[key])
            if not path.is_absolute() or len(path.parts) < 3 or ".." in path.parts:
                raise ValueError("Use a dedicated absolute worker directory for " + key)
        for n in nodes:
            if not n.get("control_ip") or "REPLACE" in n["control_ip"]:
                raise ValueError("Replace control IP placeholders before execution")
            for key in ("rdma_hca_by_local_rank", "checkpoint_ips"):
                if len(n.get(key, [])) != g:
                    raise ValueError(f"node{n['id']}: {key} requires one entry per local rank")
                if any("REPLACE" in v for v in n[key]):
                    raise ValueError("Replace all network placeholders before execution")
            if len(n.get("cpu_sets_by_local_rank", [])) != g:
                raise ValueError("Explicit disjoint CPU affinity is required per rank")
            sets = [set(s) for s in n["cpu_sets_by_local_rank"]]
            sizes = (16, 32) if is_local(cluster) else (16,)
            if any(len(s) not in sizes for s in sets):
                raise ValueError(f"Expected {sizes} distinct logical CPUs per rank")
            if sum(map(len, sets)) != len(set().union(*sets)):
                raise ValueError("Rank CPU sets must be disjoint")
            if not isinstance(n.get("gid_index"), int):
                raise ValueError("Set each node's GID index explicitly")
        if not config["training"].get("mock_data") and not cluster["data"].get("preprocessed_prefix"):
            raise ValueError("Set the WikiText indexed dataset prefix")
        if config["training"].get("mock_data") and not config.get("smoke", False):
            raise ValueError("Mock data is allowed only in an explicitly marked smoke profile")


def cases(config):
    result = []
    for exp in config["experiments"]:
        for model in exp["models"]:
            for operation in exp["operations"]:
                for scheme in config["schemes"]:
                    key = f"{exp['id']}-{model}-{scheme}-{operation}"
                    nodes = config["parallelism"]["nodes"]
                    coding = coding_layout(scheme, nodes)
                    if exp["figure"] == "fig13":
                        k, m = exp.get("coding_k"), exp.get("coding_m")
                        if (nodes != 8 or scheme != "concord" or model != "14b"
                                or operation not in ("save", "sw", "hw1")
                                or type(k) is not int or type(m) is not int or (k, m) not in FIG13_LAYOUTS):
                            raise ValueError("Invalid Figure 13 coding experiment")
                        # n is the POA group size. Only k+m columns are active in each stripe.
                        coding.update(coding_k=k, coding_m=m, storage_multiplier=(k+m)/k)
                    case = dict(id=key, experiment=exp["id"], figure=exp["figure"], model=model,
                                       scheme=scheme, operation=operation,
                                       nodes=nodes, **coding,
                                       unsupported=(scheme == "gemini2" and operation == "hw2"))
                    if exp["figure"] == "fig16":
                        mode = exp.get("async_parity")
                        if mode not in ("off", "on") or scheme != "concord" or operation not in ("save", "hw1"):
                            raise ValueError("Invalid Figure 16 parity comparison")
                        case["async_parity"] = mode
                    case["failed_node_ids"] = failed_nodes(case)
                    case["failed_node_count"] = len(case["failed_node_ids"])
                    result.append(case)
    if len({c["id"] for c in result}) != len(result):
        raise ValueError("Duplicate case definitions")
    return result


def coding_layout(scheme, nodes):
    if scheme in ("basic_ec", "concord"):
        return dict(coding_k=nodes-2, coding_m=2, coding_group_nodes=nodes,
                    replicas=None, storage_multiplier=nodes/(nodes-2))
    if scheme == "eccheck":
        return dict(coding_k=2, coding_m=2, coding_group_nodes=4,
                    replicas=None, storage_multiplier=2.0)
    copies = 2 if scheme == "gemini2" else 3
    return dict(coding_k=None, coding_m=None, coding_group_nodes=4,
                replicas=copies, storage_multiplier=float(copies))


def failed_nodes(case):
    if case["operation"] == "train":
        return []
    # Match the baseline's physical-node rig layout; ECCHECK derives these roles
    # internally and rejects mismatched explicit rank lists.
    if case["scheme"] == "eccheck":
        clusters = case.get("nodes", 4)//4
        # Original SW restores rig1 in EVERY group; HW targets cluster0 only.
        # Node-aware groups are interleaved, not contiguous four-host ranges.
        return {"save": [], "sw": list(range(clusters, 2*clusters)),
                "hw1": [2*clusters], "hw2": [clusters, 2*clusters]}[case["operation"]]
    if case["scheme"] == "basic_ec" and case["operation"] == "sw":
        return [2]
    return {"save": [], "sw": [0], "hw1": [0], "hw2": [0, 1]}[case["operation"]]


def workload_id(case):
    if case.get("figure") == "fig13":
        return f"{case['model']}-concord-k{case['coding_k']}-m{case['coding_m']}"
    suffix = "-parity-" + case["async_parity"] if "async_parity" in case else ""
    return f"{case['model']}-{case['scheme']}{suffix}"


def workload_groups(selected):
    """One saved checkpoint per model/system, shared by all selected operations."""
    groups = {}
    for case in selected:
        if case["unsupported"]: continue
        key = workload_id(case)
        groups.setdefault(key, dict(id=key, model=case["model"], scheme=case["scheme"], cases=[]))["cases"].append(case)
    return list(groups.values())


def training_case(model):
    return dict(id="train-"+model, model=model, scheme="baseline", operation="train")


def job(cluster, config, case, node, repo, run_id, repeat, phase, port, attempt="first", checkpoint=None):
    """Build argv directly; never append overrides to legacy shell defaults."""
    p, t = config["parallelism"], config["training"]
    model, scheme = config["models"][case["model"]], case["scheme"]
    training = phase == "train"
    if phase not in ("train", "save", "prepare", "measure") or training != (case["operation"] == "train"):
        raise ValueError("Unknown AE phase: " + phase)
    if is_local(cluster) and training:
        port += 128 * len(SCHEMES)
    elif is_local(cluster):
        # Separate consecutive A800 jobs and their native RDMA control ports.
        # Keep the offsets stable even when the run selects a subset of cases.
        stage = "save" if phase == "prepare" else case["operation"]
        port += 128 * SCHEMES.index(scheme) + 24 * ("save", "sw", "hw1", "hw2").index(stage)
    leaf = f"repeat-{repeat:02d}-{attempt}"
    if not training:
        checkpoint = checkpoint or f"{cluster['checkpoint_root']}/{run_id}/{case['id']}/{leaf}"
    output = f"{repo}/AE/results/{run_id}/{case['id']}/{leaf}/{phase}/node{node['id']}"
    failed = [i * p["gpus_per_node"] + g for i in failed_nodes(case) for g in range(p["gpus_per_node"])]
    warmup = config["sampling"]["warmup_iterations"]
    measured = config["sampling"]["measured_repeats"]
    # Runtime history belongs in the controller manifest, not the SSH/torchrun
    # argument/environment payload (a prior traceback can exceed ARG_MAX).
    descriptor = {k: v for k, v in case.items() if k not in ("status", "repeats", "error")}
    metadata = dict(case=descriptor, repeat=repeat, phase=phase, first_measured_iteration=warmup+1,
                    measured_repeats=measured,
                    expected_world=p["nodes"]*p["gpus_per_node"], failed_ranks=failed,
                    cpu_sets=node.get("cpu_sets_by_local_rank", []), checkpoint=checkpoint,
                    output=output, smoke=config.get("smoke", False))
    environment = dict(PYTHONPATH=repo, PYTHONUNBUFFERED="1", CUDA_DEVICE_MAX_CONNECTIONS="1",
        CUDA_VISIBLE_DEVICES=node.get("cuda_visible_devices", ",".join(map(str, node["gpu_ids"]))),
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
        # ibv_fork_init enables MADV_DONTFORK bookkeeping. Its ranges must use
        # the actual hugepage size, including for non-page-sized tensor slices.
        # Export before torchrun imports NCCL/libibverbs; setting it in save is late.
        RDMAV_HUGEPAGES_SAFE="1",
        AE_JOB=json.dumps(metadata, separators=(",", ":")),
        NCCL_SOCKET_IFNAME=cluster["network"]["socket_interface"],
        GLOO_SOCKET_IFNAME=cluster["network"]["socket_interface"], NCCL_IB_DISABLE="0",
        NCCL_IB_HCA=",".join(cluster["network"]["nccl_hca"]),
        NCCL_IB_GID_INDEX=str(node.get("gid_index", 1)), NCCL_PROTO=cluster["network"]["nccl_protocol"],
        NCCL_NET_GDR_LEVEL=str(cluster["network"]["nccl_gdr_level"]), NCCL_DEBUG="WARN",
        ECCHECK_USE_ASIO="false", CONCORD_ENABLE_RECOVERY_PARITY_REPAIR="1", CONCORD_RECOVERY_SKIP_PADDING="0")
    for prefix in PREFIXES:
        environment[prefix+"_RANKS_PER_NODE"] = str(p["gpus_per_node"])
        environment[prefix+"_INTERFACE"] = cluster["network"]["socket_interface"]
        for local, hca in enumerate(node.get("rdma_hca_by_local_rank", [])):
            environment[f"{prefix}_LOCAL_RANK_NIC_{local}"] = hca
        for member in cluster["nodes"]:
            for local, ip in enumerate(member.get("checkpoint_ips", [])):
                environment[f"{prefix}_RANK_IP_{member['id']*p['gpus_per_node']+local}"] = ip
    # Explicit optional native tunables, common across repetitions.
    environment.update({k: str(v) for k, v in config.get("native_environment", {}).items()})
    if is_local(cluster):
        # TCP uses loopback; explicit local HCA binding selects the RDMA path.
        # rdma_device_utils deliberately gives nonempty RANK_IP precedence over
        # LOCAL_RANK_NIC, so clear inherited rank IPs instead of setting 127/8.
        for prefix in (*PREFIXES, "ECNAIVE"):
            environment[prefix+"_BASE_IP"] = "127.0.0.1"
            for rank in range(p["nodes"]): environment[f"{prefix}_RANK_IP_{rank}"] = ""
    limiter = cluster.get("nic_limiter", {})
    if limiter.get("enabled") and not training:
        import os
        session = digest([run_id, case["id"], phase, attempt])[:24]
        environment.update(LD_PRELOAD=limiter["library"]+(":"+os.environ["LD_PRELOAD"] if os.environ.get("LD_PRELOAD") else ""),
                           NIC_PARTITION_GBPS=str(limiter["gbps"]), NIC_PARTITION_SESSION=session,
                           NIC_PARTITION_STATS_DIR=output)
    argv = [cluster["python"], "-m", "torch.distributed.run", "--nproc_per_node", str(p["gpus_per_node"]),
            "--nnodes", str(p["nodes"]), "--node_rank", str(node["id"]), "--master_addr", cluster["nodes"][0]["control_ip"],
            "--master_port", str(port), f"{repo}/AE/scripts/entry.py"]
    flags = {"hidden-size": model["hidden_size"], "num-layers": model["layers"],
        "num-attention-heads": model["attention_heads"], "seq-length": t["sequence_length"],
        "max-position-embeddings": t["sequence_length"], "micro-batch-size": t["micro_batch_size"],
        "global-batch-size": t["global_batch_size"], "tensor-model-parallel-size": p["tp"],
        "pipeline-model-parallel-size": p["pp"], "transformer-impl": "transformer_engine",
        "tokenizer-type": "GPT2BPETokenizer", "vocab-file": cluster["data"]["vocab_file"],
        "merge-file": cluster["data"]["merge_file"], "optimizer": "adam", "lr": 0.00005,
        "min-lr": 0.00001, "lr-decay-iters": 320000, "lr-decay-style": "cosine",
        "lr-warmup-fraction": 0.05, "weight-decay": 0.01, "clip-grad": 1,
        "log-interval": 1, "eval-iters": 0, "num-workers": 0, "ckpt-format": "torch",
        "distributed-backend": "nccl", "distributed-timeout-minutes": 10,
        "seed": 1234}
    argv += ["--use-mcore-models", "--"+t["precision"],
             "--no-async-tensor-model-parallel-allreduce", "--no-scatter-gather-tensors-in-pipeline"]
    if p["tp"] > 1: argv.append("--sequence-parallel")
    if t["precision"] == "fp16":
        flags.update({"initial-loss-scale": 4096, "min-loss-scale": 1, "loss-scale-window": 100, "hysteresis": 2})
    if t.get("mock_data"):
        argv.append("--mock-data")
    else:
        argv += ["--data-path", cluster["data"]["preprocessed_prefix"], "--split", "100,0,0"]
    if not training:
        argv.append("--use-rdma")
    if training:
        flags["train-iters"] = warmup + measured
    elif scheme.startswith("gemini"):
        argv += ["--use-gemini-replicas", "--use-gemini-replicas-optimized"]
        flags.update({"gemini-replicas-num": 2 if scheme == "gemini2" else 3, "gemini-replicas-group-size": 4})
    elif scheme == "basic_ec":
        argv += ["--use-basic-ec"]; flags["basic-ec-rs-k"] = p["nodes"]-2
    elif scheme == "eccheck":
        argv += ["--use-eccheck", "--eccheck-pin-memory"]; flags["eccheck-rig-remap-offset"] = 0
    else:
        argv += ["--use-concord", "--concord-layer-exchange-encode"]
        if "async_parity" not in case or (phase in ("save", "prepare") and case["async_parity"] == "on"):
            argv.append("--concord-async-parity")
        flags.update({"concord-n": p["nodes"], "concord-k": case.get("coding_k", p["nodes"]-2),
                      "concord-m": case.get("coding_m", 2),
                      "concord-table-dir": f"{repo}/megatron/core/dist_checkpointing/strategies"})
    if phase in ("prepare", "save"):
        # Warmup, N measured saves, one disk-writing iteration, one trailing
        # iteration. The native penultimate-only policy persists just one generation.
        flags.update({"train-iters": warmup + measured + 2 if phase == "save" else 2,
                      "save": checkpoint, "save-interval": 1})
        argv.append("--ec-checkpoint-write-only-penultimate-iter")
    elif phase == "measure":
        # The persisted save iteration is warmup+N+1. Keep the dataset long
        # enough for its consumed samples plus warmup and N recovery cycles.
        # Native exit-after-forward still stops immediately after cycle N.
        flags.update({"load": checkpoint, "train-iters": 2*(warmup+measured+1),
                      "ft-inprocess-recovery-after-train-iter": 0, "ft-inprocess-recovery-repeat": measured,
                      "ft-inprocess-recovery-warmup-steps": warmup,
                      "ft-inprocess-recovery-failed-ranks": ",".join(map(str, failed))})
        argv += ["--ft-inprocess-recovery-benchmark", "--ft-inprocess-recovery-exit-after-forward", "--rerun-mode", "disabled"]
        # Dataset capacity uses a larger train-iters budget than the saving job.
        # Restore its original schedule instead of comparing the two budgets.
        argv.append("--use-checkpoint-opt_param-scheduler")
        if case["operation"] == "sw":
            argv.append("--ft-inprocess-recovery-software-failure")
        if scheme == "concord" and case["operation"] != "sw":
            argv += ["--concord-async-recovery-forward", "--concord-recovery-only-teardown"]
            if case.get("async_parity", "on") == "on":
                argv.append("--concord-recovery-async-parity")
            flags["concord-recovery-safe-point"] = "optimizer_step"
        if case["operation"] == "hw2":
            if scheme == "eccheck": argv.append("--use-eccheck-two-failures")
            if scheme == "basic_ec": argv.append("--basic-ec-require-hw2")
    for key, value in flags.items():
        argv += ["--"+key, str(value)]
    return dict(argv=argv, env=environment, repository=repo, output=output,
                checkpoint=checkpoint, timeout=cluster.get("job_timeout_seconds", 2400))


def select(config, experiments=None, models=None, schemes=None):
    config = copy.deepcopy(config)
    if schemes:
        if set(schemes) - set(config["schemes"]): raise ValueError("Unknown scheme selection")
        config["schemes"] = schemes
    if experiments and set(experiments) - {e["id"] for e in config["experiments"]}: raise ValueError("Unknown experiment")
    if models and set(models) - set(config["models"]): raise ValueError("Unknown model")
    config["experiments"] = [e for e in config["experiments"] if not experiments or e["id"] in experiments]
    for e in config["experiments"]:
        e["models"] = [m for m in e["models"] if not models or m in models]
    if not cases(config): raise ValueError("Empty experiment selection")
    return config
