# A800 single-host simulation

Run the 2.7B model on four A800 GPUs. Each GPU represents one logical node.
The default matrix covers Save, SW, HW1, and HW2 for five schemes. Gemini2
does not support HW2, leaving 19 cases with five samples each.

## Configure the host

Use the [training dependencies](AE_INSTRUCTION.md#software-environment) with
two active InfiniBand adapters on the same fabric. Run inside a GPU allocation.
The example uses 128 logical CPUs and local NVMe for the temporary checkpoint.
The reference full sweep reserved 704 GiB of host memory.
On hucc the launcher selects the installed HPC-X UCX and UCC libraries
and defaults to two parallel build jobs.

```bash
cp AE/configs/a800-single.example.json AE/configs/a800-single.local.json
```

Edit the local copy before running.

- Set the Python, repository, checkpoint, GPT-2 vocabulary and merge paths.
  Use a dedicated checkpoint directory with enough space for one generation.
- Set `rdma_hcas` and `cpu_sets_by_rank` for your topology. Ranks 0–1 use
  the first adapter and 2–3 use the second. The example pairs 16 cores and
  their SMT siblings per rank. For a smaller allocation, omit
  `cpu_sets_by_rank` to use 16 distinct logical CPUs per rank (64 total).
- Set `nic_limiter.library` to the external calendar limiter. It must be
  installed separately on the host. Each logical node shares an 80 Gbps
  transmit budget and an 80 Gbps receive budget across its checkpoint QPs.

## Run

From the repository root, preview the plan and run the main experiment.
The launcher reads `AE/configs/a800-single.local.json` and selects 2.7B.

```bash
bash AE/run_e2e.sh --platform a800 --dry-run
bash AE/run_e2e.sh --platform a800 --build
```

The main command uses indexed data. If only the tokenizer files are available,
add `--mock-data` for a synthetic smoke test. Both modes require GPT-2
vocabulary and merge files. GPU ordinals in `--gpus` refer to the inherited
`CUDA_VISIBLE_DEVICES` mask.

For a quick 335M check, run only Concord Save.

```bash
bash AE/run_e2e.sh --platform a800 \
  --config AE/configs/e2e-a800-335m.json --schemes concord \
  --experiments saving --run-id quick-335m --mock-data --build
```

## Slurm example for hucc

Submit from the host after placing the checkout and local inventory in the
Concord container. Adjust the checkout and wrapper paths for your installation.

```bash
CONTAINER=Concord sbatch --partition=gpu-test --gres=gpu:a800:4 \
  --cpus-per-task=128 --mem-per-gpu=176G --time=02:15:00 \
  ~/rdma-nic-partition/run-exec-longcleanup.sh \
  bash /workspace/Megatron-LM/AE/run_e2e.sh \
  --platform a800 --mock-data --run-id a800-smoke --build
```

## Profile and results

[The 2.7B profile](configs/e2e-a800-2p7b.json) uses 32 layers, hidden size
2560, 32 attention heads, TP1/PP4, FP16, sequence length 1024, micro-batch
4 and global batch 16. The default uses host memory for checkpoint sends.
Concord uses asynchronous parity, a reusable exchange thread pool and
`layer_sid_chunk` ordering. To use the original scheduling, remove
`CONCORD_REUSE_EXCHANGE_THREADS` and `CONCORD_LAYER_FRONTIER_ORDER` from a
local copy of the workload and pass it with `--config`.

Open `AE/results/a800-main/summary.csv` for the main experiment. The Slurm
example uses `--run-id a800-smoke`, so its outputs are in `AE/results/a800-smoke/`.
Each scheme writes one checkpoint,
reuses it across the selected in-process recovery modes, then removes it after
success. Use the same command with `--resume` to continue an interrupted run
with unchanged code, allocation and configuration.

```bash
bash AE/status.sh --run-dir AE/results/a800-main
bash AE/report.sh --run-dir AE/results/a800-main
```

The full 2.7B pilot used GPU-direct sends for Gemini and Concord.
Only Concord Save has been measured with the new host-side scheduling.
Keep results from these configurations separate.
