"""Standalone L20 SSH actions. Probe and file installation need only Python."""
import base64
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def cpu_sets(allowed, root=Path("/sys/devices/system/cpu")):
    # Keep SMT siblings together, including when the two threads are numbered 64 apart.
    cores = {}
    for cpu in sorted(allowed):
        topology = root / f"cpu{cpu}" / "topology"
        key = (topology / "thread_siblings_list").read_text().strip()
        cores.setdefault(key, []).append(cpu)
    groups = list(cores.values())
    width = len(groups[0])
    if len(allowed) != 128 or 16 % width or any(len(g) != width for g in groups):
        raise RuntimeError("Expected 128 available logical CPUs with uniform SMT")
    return [sorted(sum(groups[i:i+16//width], [])) for i in range(0, len(groups), 16//width)]


def links(control, root=Path("/sys/class/infiniband")):
    # All four native extensions use port 1 and GID 1.
    devices = {}
    for hca in sorted(root.glob("erdma_*")):
        port = hca / "ports/1"
        if not (port / "state").read_text().startswith("4:"):
            raise RuntimeError(f"{hca.name} port 1 is down")
        addr = ipaddress.IPv6Address((port / "gids/1").read_text().strip()).ipv4_mapped
        if not addr or addr.is_unspecified or str(addr) in devices:
            raise RuntimeError(f"{hca.name} needs a distinct IPv4-mapped GID at index 1")
        devices[str(addr)] = hca.name
    if len(devices) != 2 or control not in devices:
        raise RuntimeError(f"Expected two eRDMA ports including SSH control address {control}, got {devices}")
    ips = sorted(devices, key=lambda ip: ip != control)
    return [devices[ip] for ip in ips], ips


def topology():
    control = str(ipaddress.IPv4Address(os.environ["SSH_CONNECTION"].split()[2]))
    interfaces = json.loads(subprocess.check_output(["ip", "-j", "-4", "addr", "show"]))
    names = [i["ifname"] for i in interfaces if any(a["local"] == control for a in i["addr_info"])]
    if len(names) != 1:
        raise RuntimeError("Cannot identify SSH control interface for " + control)
    hcas, ips = links(control)
    return dict(control_ip=control, cpu_sets_by_local_rank=cpu_sets(os.sched_getaffinity(0)),
                gid_index=1, rdma_hca_by_local_rank=[h for h in hcas for _ in range(4)],
                checkpoint_ips=[ip for ip in ips for _ in range(4)]), names[0]


def probe(payload):
    node, interface = topology()
    names = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                    text=True).splitlines()
    if len(names) != 8 or any("L20" not in name for name in names):
        raise RuntimeError(f"Expected eight L20 GPUs, found {names}")
    node["gpu_ids"] = list(range(8))
    missing = [p for p in payload["paths"] if not Path(p).is_file()]
    return dict(node=node, interface=interface, missing=missing,
                boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def install_data(payload):
    path = Path(payload["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "data"
        tmp.write_bytes(sys.stdin.buffer.read())
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != payload["sha256"]:
            raise RuntimeError("Bad transfer checksum for " + str(path))
        try:
            os.link(tmp, path)
        except FileExistsError:  # Another worker on shared storage may have installed it.
            if hashlib.sha256(path.read_bytes()).hexdigest() != payload["sha256"]:
                raise RuntimeError("Refusing to overwrite " + str(path))
    return {"installed": str(path)}


def cache_identity(paths):
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def indices(payload):
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python")
    sys.path.insert(0, payload["repository"])
    from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
    from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
    from megatron.training.tokenizer.tokenizer import _GPT2BPETokenizer

    spec = payload["spec"]
    tokenizer = _GPT2BPETokenizer(spec["vocab-file"], spec["merge-file"])
    prefix = spec["data-path"]
    root = Path(prefix) / "cache/GPTDataset_indices"
    root.mkdir(parents=True, exist_ok=True)

    def make(count, cache=None):
        config = GPTDatasetConfig(random_seed=int(spec["seed"]), sequence_length=int(spec["seq-length"]),
            blend=([prefix], None), split=spec["split"], tokenizer=tokenizer, reset_position_ids=False,
            reset_attention_mask=False, eod_mask_loss=False, path_to_cache=cache)
        return BlendedMegatronDatasetBuilder(GPTDataset, [count, 0, 0], lambda: True, config).build()[0]

    files = {}
    for count in spec["counts"]:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            key = make(count, tmp).unique_description_hash
            paths = sorted(Path(tmp).glob(key + "-GPTDataset-train-*"))
            if len(paths) != 4:
                raise RuntimeError(f"Incomplete GPTDataset cache for {count} samples")
            for src in paths:
                dest = root / src.name
                try:
                    os.link(src, dest)
                except FileExistsError:
                    if dest.read_bytes() != src.read_bytes():
                        raise RuntimeError("Conflicting GPTDataset cache file " + str(dest))
                files.update(cache_identity([dest]))
        restored = make(count)
        if restored.unique_description_hash != key or len(restored) < count:
            raise RuntimeError(f"Cannot reopen index cache for {count} samples")
        for i in (0, count - 1):
            if restored[i]["tokens"].numel() != int(spec["seq-length"]):
                raise RuntimeError("Unexpected GPTDataset token count")
    return files


if __name__ == "__main__":
    payload = json.loads(base64.b64decode(sys.argv[1]))
    result = {"probe": probe, "install_data": install_data, "indices": indices}[payload["action"]](payload)
    print("AE_NODE_RESULT " + json.dumps(result))
