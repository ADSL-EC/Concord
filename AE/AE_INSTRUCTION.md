# Concord Artifact Evaluation Instructions

## Artifact Overview

This artifact evaluates Concord, Gemini2, Gemini3, BasicEC, and ECCheck in
Megatron-LM. Both platforms use `AE/run_e2e.sh`. For the main single-host
experiment, follow the [A800 guide](A800_SINGLE.md). The rest of this guide
covers L20 saving and recovery (Figures 9–11) and scalability (Figure 12).

## Getting Started Instructions

### Cluster Setup and Access

The L20 experiments require four nodes with eight L20 GPUs each; scalability
requires up to sixteen nodes. The example profile uses 128 logical CPUs,
approximately 1 TB host memory, and two eRDMA devices per node.

SSH access details and the artifact checkout will be supplied separately.
Register your public key and confirm passwordless SSH from the Linux control
node to every worker. Reserve exclusive use of the cluster during measurements.

### Software Environment

Workers need compatible NVIDIA driver/CUDA, PyTorch/NCCL, Transformer Engine,
Apex, C++17 build tools, Boost, ISA-L, and RDMA libraries/provider. Compile
extensions with the training Python environment. Administrators prepare
memlock, peer-memory support, `/dev/shm`, and any required hugepages beforehand.

### Configure and Run

From the supplied checkout:

```bash
cp AE/configs/cluster.example.json AE/configs/cluster.local.json
# Fill worker addresses, Python/data paths, GPU/CPU affinity, and RDMA settings.
bash AE/run_e2e.sh --platform l20 --build
```

Replace all network placeholders. Prepare identical GPT-2 vocabulary/merge
files and indexed training data on all workers. Build completion prints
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
global batch size 16, FP16, and TP8/PP4/DP1. For each model/system, one job
runs saving for multiple iterations: two warmup iterations, five measured
middle iterations, one iteration that writes a checkpoint, and one trailing
iteration. Only the middle five supply Fig.9 statistics. The single persisted
checkpoint is reused by SW/HW1 and, when selected, HW2. Each recovery mode runs
five consecutive in-process cycles in one job. Cleanup happens after all
selected operations for that model/system finish. No extra validate job runs.

CSV saving time uses the native D2H/communication/coding pipeline window;
iteration time is training plus this core save time. Bulk recovery includes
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

Read `recovery_s` and `wasted_time_s`; the latter sums recovery
latency and the following training iteration time.

### Exp4: Node Scalability — Figure 12

Evaluate 14B saving, SW, and HW1 at 4/8/16 nodes. Fill the larger inventory,
then build once and run the scales sequentially:

```bash
cp AE/configs/cluster16.example.json AE/configs/cluster16.local.json
bash AE/run_scalability.sh --build
```

Read the combined results in `AE/results/l20-scale/summary.csv`.
Use `--nodes 4 8` to select fewer scales. BasicEC/Concord use RS(2,2),
RS(6,2), and RS(14,2); ECCheck retains RS(2,2), and replica counts remain
unchanged. ECCheck SW affects one member per four-node group, hence 1/2/4
physical nodes. Tables record failure sets and keep each scale's statistics separate.

### Results, Progress, and Resume

```bash
bash AE/status.sh --run-dir AE/results/l20-main
bash AE/report.sh --run-dir AE/results/l20-main
bash AE/stop.sh --run-dir AE/results/l20-main
```

Each `AE/results/<run-id>/` contains `samples.csv` (individual repetitions),
`summary.csv` (cycle statistics), `breakdown.csv` (Fig.15(a)/(b) stage values),
`README.md` (navigation),
`manifest.json`, and raw diagnostics. Failed/incomplete cases receive no mean;
unsupported cases are not zero measurements. No manual log extraction is needed.

Scalability has a parent summary plus child runs suffixed `-n4`, `-n8`, and
`-n16`; retain all directories when collecting results. Resume with the original
command plus `--resume`, keeping code and configuration unchanged. Successful
cases are not repeated. A shared checkpoint is cleaned after its entire
model/system sequence succeeds; failed sequences retain it for diagnosis/resume.

See [operational details](AE_DETAILS.md) for
configuration fields, exact timing boundaries, and troubleshooting.
