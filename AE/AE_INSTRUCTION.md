# Concord Artifact Evaluation Instructions

## Artifact Overview

This artifact evaluates Concord, Gemini2, Gemini3, BasicEC, and ECCheck in
Megatron-LM. Both platforms use `AE/run_e2e.sh`. For the main single-host
experiment, follow the [A800 guide](A800_SINGLE.md). The rest of this guide
covers L20 saving and recovery (Figures 9–11), scalability (Figure 12),
and the breakdown and Piggyback results (Figures 15 and 16).

## Getting Started Instructions

### Reviewer access

We will share one SSH private key for both A800 and L20 in a **HotCRP**
comment for artifact reviewers. Save it locally as `concord_ae` and run
`chmod 600 concord_ae` on Linux or macOS. Run the SSH commands below from
the directory containing the key.

#### A800

```bash
ssh -o IdentitiesOnly=yes -i ./concord_ae -p 26222 root@182.43.57.115
```

On the first connection, verify the ED25519 host fingerprint before accepting it.

```text
SHA256:TcZYnE5psjolyTrC7sDwvU5NmnbaVAoG8SZZb/9MRfo
```

Once connected, run `cd /workspace/Megatron-LM` and follow the
[A800 experiment commands](A800_SINGLE.md#run).

#### L20

On the day of your scheduled evaluation, we will provide the designated
control node's public IP address and username in **HotCRP**. Replace
`USER` and `L20_IP` below with those values.

```bash
ssh -o IdentitiesOnly=yes -i ./concord_ae USER@L20_IP
```

Log in only to this node. Run all L20 commands from the repository root
there, including the 4/8/16-node scalability experiments. The controller
launches jobs on the workers and collects their results automatically.
Keep the private key on your own computer.

### Cluster Setup and Access

The L20 experiments require four nodes with eight L20 GPUs each; scalability
requires up to sixteen nodes. The example profile uses 128 logical CPUs,
approximately 1 TB host memory, and two eRDMA devices per node.

We will prepare the worker inventories and internal SSH access for the
provided cluster. On your own cluster, configure passwordless SSH and verify
host keys from the control node to every worker, including itself if it is a
worker. Reserve exclusive use of the cluster during measurements.

### Software Environment

Workers need compatible NVIDIA driver/CUDA, PyTorch/NCCL, Transformer Engine,
Apex, C++17 build tools, Boost, ISA-L, and RDMA libraries/provider. Compile
extensions with the training Python environment. Administrators prepare
memlock, peer-memory support, `/dev/shm`, and any required hugepages beforehand.

### Configure and Run

On your own cluster, create `AE/configs/cluster.local.json` from
`AE/configs/cluster.example.json`. Fill in worker addresses, Python and data
paths, GPU and CPU affinity, and RDMA settings. Prepare identical GPT-2
vocabulary and merge files and indexed training data on all workers.

On the prepared L20 control node, run the following command.

```bash
bash AE/run_e2e.sh --platform l20 --build
```

Build completion prints
`BUILD_COMPLETE`. The same command then runs the four-node matrix and writes
`AE/results/l20-main/summary.csv`. To compile separately, use `--build-only`
and omit `--build` when running with the resulting build.

Scripts also work from outside the repository when invoked by absolute path.
Relative configuration/result arguments always resolve against the repository
root. Add `--dry-run` to build/run commands to inspect plans without SSH.

### Optional Smoke Test

```bash
bash AE/run_e2e.sh --platform l20 \
  --config AE/configs/smoke.json --run-id smoke-01
```

Run this smaller-model smoke test only when needed; it is not part of the default E2E sequence.
Completion prints `RUN_COMPLETE`; smoke results are kept separate.

## Detailed Instructions

### Common Configuration and Measurements

The L20 workloads are 10B/14B/20B, sequence length 1024, micro-batch size 4,
global batch size 16, FP16, and TP8/PP4/DP1.

For Figures 9 and 11, E2E first trains each selected model once without
checkpointing. After two warmup steps, it takes the maximum time across ranks
for each of five steps. All schemes share their mean T for that model.
See `training_baseline.csv` for the five times and T.

For each model/system, one job
runs saving for multiple iterations: two warmup iterations, five measured
middle iterations, one iteration that writes a checkpoint, and one trailing
iteration. Only the middle five supply Fig.9 statistics. The single persisted
checkpoint is reused by SW/HW1 and, when selected, HW2. Each recovery mode runs
five consecutive in-process cycles in one job. Cleanup happens after all
selected operations for that model/system finish. No extra validate job runs.

CSV saving time uses the native D2H/communication/coding pipeline window.
Fig.9 iteration time equals T plus saving time. Bulk recovery includes
network/decode/state reconstruction and state injection/H2D. Workspace
allocation, file I/O, initialization and setup barriers are excluded.
Concord enables asynchronous parity by default and retains the last-model-H2D
completion milestone for HW recovery; overlapping stage times are not summed.
Setup diagnostics remain in raw logs without extra CSV columns. Existing logs
can be reprocessed with `AE/report.sh`, without rerunning completed experiments.
Recovery is simulated in-process, without physical node replacement or restart.

The command in [Configure and Run](#configure-and-run) runs the full sequence.
Experiment filters below select subsets. A recovery-only run prepares one
checkpoint per model/system using two iterations, then reuses it across modes;
it does not run an unrequested saving benchmark.

### Exp1: Checkpoint Saving — Figure 9

Compare saving and iteration time across all three models and five systems.

```bash
bash AE/run_e2e.sh --platform l20 \
  --experiments saving --run-id saving-01
```

Read `save_ready_s` and `iteration_with_save_s` in the result tables.
Fig.15(a) reuses native D2H/Net/Enc timings from these same save iterations;
Fig.15(b) reuses HW1 Net/Dec/H2D timings. Both are in `breakdown.csv`, with no
extra experiments. Stage timings overlap and must not be summed to obtain E2E.

### Exp2: SW and HW1 Recovery — Figure 10

Compare software and single-node hardware recovery across the same workloads.

```bash
bash AE/run_e2e.sh --platform l20 \
  --experiments recovery --run-id recovery-01
```

Filter `operation` by `sw` or `hw1`, then read `recovery_s`.
Fig.15(b) stage timings are exported from the same HW1 runs.

### Exp3: HW2 Recovery — Figure 11

Evaluate two-node recovery on 14B. Gemini2 is marked unsupported.

```bash
bash AE/run_e2e.sh --platform l20 \
  --experiments two_failures --run-id hw2-01
```

Read `recovery_s` and `wasted_time_s`. Fig.11 wasted time equals T plus HW2 recovery time.

### Exp4: Node Scalability — Figure 12

Evaluate 14B saving, SW, and HW1 at 4/8/16 nodes. On your own cluster, first
configure `AE/configs/cluster16.local.json` from `AE/configs/cluster16.example.json`.
On the provided cluster, run the following command on the same control node.

```bash
bash AE/run_scalability.sh --build
```

Read the combined results in `AE/results/l20-scale/summary.csv`.
Use `--nodes 4 8` to select fewer scales. BasicEC/Concord use RS(2,2),
RS(6,2), and RS(14,2); ECCheck retains RS(2,2), and replica counts remain
unchanged. ECCheck SW affects one member per four-node group, hence 1/2/4
physical nodes. Tables record failure sets and keep each scale's statistics separate.

### Figure 16

After E2E prints `RUN_COMPLETE`, choose the command for the same platform.
The A800 simulation uses 2.7B. L20 uses 10B, 14B and 20B.

```bash
bash AE/run_piggyback.sh --platform a800 --mock-data
bash AE/run_piggyback.sh --platform l20
```

Piggyback reuses the latest compatible E2E build. Add `--build` for a standalone
run. Use the same input mode as E2E. The A800 demo uses synthetic data.
For each model, Concord runs Save and HW1 with async parity off, then repeats
with it on. Each pair shares one checkpoint, which is cleaned up before
the next pair. Both modes repair parity and use layer-wise recovery.
Use `--models 14B` for a single L20 model or `--dry-run` to preview the plan.

Open `AE/results/a800-fig16/fig16.csv` or `AE/results/l20-fig16/fig16.csv`.
Each row compares five-cycle means in seconds. Positive `reduction_pct`
means that enabling async parity reduced elapsed time.

| Panel | Operation | Time | Next iteration |
| --- | --- | --- | --- |
| 16(a) | Save | Core saving window | Following training step, excluding its checkpoint |
| 16(b) | HW1 | Through the last model H2D | First-layer forward start to step end on recovering ranks |

HW1 recovery and the next iteration overlap. The two times cannot be added.

### Plot the results

Both experiments write tables without plotting. After both runs, select
the corresponding platform. Plotting requires only Matplotlib and the
two CSV files listed below. It can run on another machine without GPUs.

```bash
python3 -m pip install -r AE/requirements-analysis.txt
bash AE/plot.sh --platform a800
```

For L20, replace `a800` with `l20`. The A800 command reads
`AE/results/a800-main/summary.csv` and `AE/results/a800-fig16/fig16.csv`.
It writes Figures 9–11, 15(a,b) and 16 in PDF and PNG to
`AE/results/a800-figures/`. Use `--only main` or `--only piggyback` for one run.

Figure 15 uses the 14B profile when present, otherwise the first model with
Save or HW1 measurements (2.7B on the default A800 profile). The stage
times overlap. E2E uses the measured interval. Panel 15(c) requires three
separate pipeline configurations outside these runs.

For custom run names, specify both directories and the destination.

```bash
bash AE/plot.sh --platform a800 \
  --main-dir AE/results/my-main --piggyback-dir AE/results/my-piggyback \
  --output-dir AE/results/my-figures
```

### Results, Progress, and Resume

```bash
bash AE/status.sh --run-dir AE/results/l20-main
bash AE/report.sh --run-dir AE/results/l20-main
```

The report command above regenerates CSV files from saved records.
Each main E2E run in `AE/results/<run-id>/` contains `samples.csv` (individual repetitions),
`summary.csv` (cycle statistics), `training_baseline.csv` (training times for Figures 9 and 11),
`breakdown.csv` (Fig.15(a)/(b) stage values),
`README.md` (navigation),
`manifest.json`, and raw diagnostics. Failed/incomplete cases receive no mean;
unsupported cases are not zero measurements. No manual log extraction is needed.

Scalability has a parent summary plus child runs suffixed `-n4`, `-n8`, and
`-n16`; retain all directories when collecting results. Resume with the original
command plus `--resume`, keeping code and configuration unchanged. Successful
cases are not repeated. A shared checkpoint is cleaned after its entire
model/system sequence succeeds; failed sequences retain it for diagnosis/resume.

### Stop and restart from scratch

On the original Linux controller, choose one command. No separate stop step is needed.

```bash
bash AE/cleanup.sh --platform a800 --all
bash AE/cleanup.sh --platform l20 --all
bash AE/cleanup.sh --platform l20 --run-id l20-main
```

L20 cleanup uses SSH and the original inventories. Add `--dry-run` to preview
without stopping training. The L20 defaults are `l20-main`, `l20-fig16` and
`l20-scale` (including its children). Cleanup removes recorded checkpoints and
archives results under `AE/results/archive/<timestamp>/` on each machine.
Rerun the original command without `--resume`.

See [operational details](AE_DETAILS.md) for
configuration fields, exact timing boundaries, and troubleshooting.
