# A800 single-host simulation

Run the 2.7B model on four A800 GPUs. Each GPU represents one logical node.
The default matrix covers Save, SW, HW1, and HW2 for five schemes. Gemini2
does not support HW2, leaving 19 cases with five samples each.
The run starts with one training-only job for all five schemes. It warms up for
two iterations and averages the next five.

Reviewers can [connect to the prepared container](AE_INSTRUCTION.md#reviewer-access)
using the private key we will provide in a **HotCRP** comment, then skip to [Run](#run).

## Configure the host

Run directly in the training environment on a dedicated A800 server.
The server needs the [training dependencies](AE_INSTRUCTION.md#software-environment)
and two active InfiniBand adapters on the same fabric. The example uses
128 logical CPUs and local NVMe for the temporary checkpoint.

If the host is already configured, skip to [Run](#run). Otherwise, create
the local inventory from the repository root.

```bash
cp AE/configs/a800-single.example.json AE/configs/a800-single.local.json
```

Edit the local copy before running.

- Set the Python, repository, checkpoint, GPT-2 vocabulary and merge paths.
  Use a dedicated checkpoint directory with enough space for one generation.
- Set `gpu_ordinals`, `rdma_hcas` and `cpu_sets_by_rank` for your topology.
  The default selects the first four visible GPUs. Ranks 0–1 use
  the first adapter and 2–3 use the second. The example pairs 16 cores and
  their SMT siblings per rank. On a smaller host, omit
  `cpu_sets_by_rank` to use 16 distinct logical CPUs per rank (64 total).
- Set `nic_limiter.library` to the external calendar limiter. It must be
  installed separately on the host. Each logical node shares an 80 Gbps
  transmit budget and an 80 Gbps receive budget across its checkpoint QPs.
- The prepared container uses `master_port_base` 11442. On another host,
  choose a base that leaves the derived TCP ports free. If binding fails,
  change the base in the local inventory and start a new run with `--build`.

## Run

In the prepared container, run the following commands in order. Both
experiments use `AE/configs/a800-single.local.json` and the 2.7B profile.
Wait for `RUN_COMPLETE` after each experiment.

```bash
cd /workspace/Megatron-LM
bash AE/run_e2e.sh --platform a800 --build --mock-data
bash AE/run_piggyback.sh --platform a800 --mock-data
bash AE/plot.sh --platform a800
```

E2E builds the native modules. Piggyback reuses that build for four cases,
running Save and HW1 with asynchronous parity off and then on. The plot
command combines both experiments.

`--mock-data` selects synthetic input and marks results as smoke tests.
For indexed data, omit the flag from both runs. Both modes need the GPT-2
vocabulary and merge files. Use `--dry-run` to preview either experiment.
GPU ordinals in `--gpus` refer to the inherited `CUDA_VISIBLE_DEVICES` mask.

For a quick 335M check, run only Concord Save.

```bash
bash AE/run_e2e.sh --platform a800 \
  --config AE/configs/e2e-a800-335m.json --schemes concord \
  --experiments saving --run-id quick-335m --mock-data --build
```

## Cleanup

Use `--resume` with unchanged settings to keep completed measurements. To
restart from scratch, run cleanup inside the same container as the experiments.
One command stops the selected training processes, waits for them to exit,
then archives the run and clears its checkpoints. Choose one command below.

```bash
bash AE/cleanup.sh --run-id a800-main   # E2E only
bash AE/cleanup.sh --run-id a800-fig16  # Piggyback only
bash AE/cleanup.sh --all                # Both default runs
```

Add `--dry-run` to preview without sending signals or changing files. The script
archives results and combined plots in `AE/results/archive/<timestamp>/`.
Worker logs are archived under the corresponding worker results directory.
It deletes recorded checkpoint generations (including retained checkpoints)
and matching limiter files. Other runs, datasets and builds stay in place.
Cleanup stops if it cannot verify ownership or confirm process exit.
Wait for `CLEANUP_COMPLETE` before reusing the run name.

Rerun the selected experiment and plot again. Use `--build` for the first
experiment after a source change, including a standalone Piggyback run.

## Profile and results

[The 2.7B profile](configs/e2e-a800-2p7b.json) uses 32 layers, hidden size
2560, 32 attention heads, TP1/PP4, FP16, sequence length 1024, micro-batch
4 and global batch 16. The default uses host memory for checkpoint sends.
Concord uses asynchronous parity, a reusable exchange thread pool and
`layer_sid_chunk` ordering. To use the original scheduling, remove
`CONCORD_REUSE_EXCHANGE_THREADS` and `CONCORD_LAYER_FRONTIER_ORDER` from a
local copy of the workload and pass it with `--config`.

Each scheme writes one checkpoint, reuses it across the selected in-process
recovery modes, then removes it after success. To continue an interrupted run,
add `--resume` with the same code, devices and configuration.

Once the first case starts, check progress from a second terminal in the
same environment.

```bash
bash AE/status.sh --run-dir AE/results/a800-main
```

Open `AE/results/a800-main/summary.csv` for the E2E means and
`AE/results/a800-fig16/fig16.csv` for the parity comparison.
The main run also writes `training_baseline.csv` for Figures 9 and 11
and `breakdown.csv` for Figure 15(a,b). Figure 16 uses the measured next step.

Find `fig09`, `fig10`, `fig11`, `fig15` and `fig16` in `AE/results/a800-figures/`,
each in PDF and PNG. To regenerate the main tables from saved records, run

```bash
bash AE/report.sh --run-dir AE/results/a800-main
```

Keep earlier GPU-direct pilot results separate from the current host-memory runs.
