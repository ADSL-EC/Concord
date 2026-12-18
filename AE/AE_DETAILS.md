# Concord deployment and measurement details

For the prepared reviewer environments, follow [the evaluation guide](README.md).
This reference covers self-deployment, measurement definitions, maintenance
and optional experiments.

- [Software and data](#software-and-data)
- [A800 host setup](#a800-host-setup)
- [L20 cluster setup](#l20-cluster-setup)
- [Build and verification](#build-and-verification)
- [Sampling and timing](#sampling-and-timing)
- [Results and troubleshooting](#results-and-troubleshooting)
- [Optional L20 experiments](#optional-l20-experiments)

## Software and data

Use Linux, NVIDIA drivers, CUDA, Python with development headers, PyTorch
with NCCL, Transformer Engine, Apex, a C++17 compiler, pybind11, Boost, ISA-L
and RDMA libraries. Compile native extensions with the Python interpreter
used for training. A800 and L20 can use different software versions.
For plots, run `python -m pip install -r AE/requirements-analysis.txt` on the
controller. Administrators should check memlock limits, tmpfs capacity and
huge pages before running. The scripts record the memory configuration
and leave instance provisioning and kernel settings to the operator.

The prepared controller checkout is at `/workspace/Megatron-LM`. Scripts
resolve relative paths from the repository root, even when launched from
another directory. Use absolute paths for external files. The controller
deploys a source snapshot to a separate worker directory. Workers start
`torchrun` there. Keep inventories in `AE/configs/*.local.json`. Local
inventories, results and build products stay out of Git and source snapshots.

Both platforms require the GPT-2 vocabulary and merges. A800 profiles
select synthetic input automatically and record it in the results.
L20 uses indexed WikiText-en. To create the index from a JSONL file with
a `text` field, run the following from the repository root.

```bash
python tools/preprocess_data.py \
  --input /data/wikitext.jsonl --json-keys text \
  --output-prefix /data/wikitext --tokenizer-type GPT2BPETokenizer \
  --vocab-file /data/gpt2-vocab.json --merge-file /data/gpt2-merges.txt \
  --append-eod --workers 8
```

Use the prefix `/data/wikitext_text_document` without the `.bin` or `.idx`
suffix. Keep the data and tokenizer files at identical paths on every worker.
The build checks their SHA-256 hashes. Record the dataset version and JSONL
conversion steps alongside the files.

## A800 host setup

Run directly in the training environment on a dedicated A800 server.
The server needs the [training dependencies](#software-and-data)
and two active InfiniBand adapters on the same fabric. The example uses
128 logical CPUs and local NVMe for the temporary checkpoint.

Create the inventory on a new host. Keep the existing local inventory on the prepared server.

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

[The 2.7B profile](configs/e2e-a800-2p7b.json) uses 32 layers, hidden size
2560, 32 attention heads, TP1/PP4, FP16, sequence length 1024, micro-batch
4 and global batch 16. The default uses host memory for checkpoint sends.
Concord uses asynchronous parity, a reusable exchange thread pool and
`layer_sid_chunk` ordering. To use the original scheduling, remove
`CONCORD_REUSE_EXCHANGE_THREADS` and `CONCORD_LAYER_FRONTIER_ORDER` from a
local copy of the workload and pass it with `--config`.

GPU ordinals passed to `--gpus` refer to the inherited `CUDA_VISIBLE_DEVICES`
mask. Follow [the A800 workflow](README.md#main-experiments-on-a800) for the
full matrix. For an optional 335M check, run only Concord Save.

```bash
bash AE/run_e2e.sh --platform a800 \
  --config AE/configs/e2e-a800-335m.json --schemes concord \
  --experiments saving --run-id quick-335m --build
```

## L20 cluster setup

Use a Linux control node. Configure worker aliases in the controller's SSH
config, verify host keys and test passwordless access to every worker, including
the controller itself if it also trains. The scripts enable strict host key
checking. Reviewers connect only to the controller and keep the reviewer key
on their own machine.

For Figures 12 and 13, the operator prepares `AE/hosts.txt` on the control
node. List one private IPv4 address or SSH alias per line in the desired
worker order, including the controller first if it trains. Blank lines and
`#` comments are allowed. The file is excluded from Git and worker snapshots.

```text
10.0.0.10
10.0.0.11
10.0.0.12
10.0.0.13
```

Run `bash AE/build.sh` once. Use `--hosts PATH` for a different list and
`--template PATH` to override the defaults in `AE/configs/cluster16.example.json`.
Only the top-level settings are used. The builder replaces the node entries.

1. SSH probes identify eight L20 GPUs, 128 logical CPUs, the control
   interface and two active eRDMA devices per worker. The native extensions
   require port 1, GID 1. Ranks 0–3 use the device matching the control IP,
   and ranks 4–7 use the second device. Each rank receives 16 logical CPUs.
2. Connection timeouts, refused connections and unreachable routes are
   reported as `L20_OFFLINE`. Authentication, host-key and hardware errors
   stop the build. The first 4, 8 or 16 reachable workers form the largest
   supported set. For example, 12 reachable hosts yield eight selected
   workers and four listed under `L20_UNUSED`.
3. The controller supplies missing WikiText `.bin` and `.idx` files and
   tokenizer files from the configured paths. The bundled GPT-2 tokenizer
   files are a fallback. Pre-stage files over 64 MiB. Existing files are
   checked by hash and never overwritten. The build deploys the source,
   compiles all schemes and verifies GPTDataset index caches on every worker.
4. `AE/build/l20.json` points to the successful manifest, with
   `cluster.local.json` alongside the manifest. Both experiments use that
   build even if a later A800 build updates `latest.json`. A missing worker
   at run time stops the experiment. Clean up interrupted runs before
   changing the list or replacing workers, then rebuild.

The operator must provision SSH access, the GPU and RDMA drivers,
`nvidia_peermem`, huge pages and dependencies before building.
For a manually managed cluster, copy `AE/configs/cluster16.example.json` to
`AE/configs/cluster16.local.json`, fill in the fields below and pass
`--cluster AE/configs/cluster16.local.json` to both experiment commands.

| Field | Configuration |
| --- | --- |
| `python` | Absolute path to the training interpreter on every worker |
| `repository` | Parent directory for snapshots, normally `/workspace/concord-ae` |
| `checkpoint_root` | Dedicated storage for AE checkpoints |
| Worker addresses | SSH aliases, control IPs, per-GPU RDMA HCAs, checkpoint IPs and GID indices |
| CPU placement | 16 logical CPUs per rank in the 128-CPU example. Check NUMA and SMT placement. |
| Network | NCCL interface, protocol and GDR settings. The example uses two eRDMA devices, Simple and host buffers. |
| Data | Absolute tokenizer paths and indexed dataset prefix |

### Figure 12 scalability

The default sweep runs Save, SW and HW1 at every size reported by the build
(4, 8 or 16). Each size has 15 cases and five samples per case.
All sizes use GPT-14B, TP8 and DP1.
PP equals the node count.

```bash
bash AE/run_scalability.sh --dry-run
bash AE/run_scalability.sh
bash AE/status.sh --run-dir AE/results/l20-scale
bash AE/report.sh --run-dir AE/results/l20-scale
```

Use `--nodes 8` for a single eight-node measurement or `--nodes 4 8` for two
sizes. Use a separate run ID to keep earlier results. For a manual inventory,
build the selected subset with the following command.

```bash
bash AE/run_scalability.sh --cluster AE/configs/cluster16.local.json \
  --nodes 4 8 --schemes concord gemini2 --run-id scale-subset --build
```

Wait for `SCALABILITY_COMPLETE` before starting the coding study. Each scale
prints `RUN_COMPLETE` and `SCALE_COMPLETE` as it finishes. The sweep holds an exclusive
lock on that set. Smaller runs use ordered prefixes of the same inventory.
An existing build must cover the largest set and match the source and machine
configuration. Resume with identical selections to skip completed sizes and modes.

| Nodes | BasicEC and Concord | ECCheck | Gemini2 and Gemini3 |
| --- | --- | --- | --- |
| 4 | RS(2,2) | One RS(2,2) group | One four-node group with two or three replicas |
| 8 | RS(6,2) | Two RS(2,2) groups | Two four-node groups |
| 16 | RS(14,2) | Four RS(2,2) groups | Four four-node groups |

For each local GPU rank, four-node groups interleave physical nodes.
With `c = nodes / 4`, group j uses `[j, j+c, j+2c, j+3c]`. ECCheck SW
recovers rig 1 in every group. This affects nodes `[1]`, `[2,3]` and
`[4,5,6,7]` at the three sizes. **ECCheck SW therefore affects multiple
nodes at the larger sizes.** HW1 recovers rig 2 of group 0 only, on node
2, 4 or 8 respectively. Other schemes target one node for SW and HW1.
See `failed_node_count`, `failed_node_ids` and the coding parameters in the CSVs.

`AE/results/l20-scale/` contains the parent configuration, status and combined
`samples.csv` and `summary.csv`. The `nodes` column separates sizes.
Run `bash AE/plot.sh --platform l20 --only scale` to generate Figure 12
from the combined `summary.csv` alone. For a custom run ID, use
`--scale-dir AE/results/<run-id>` to select the parent directory.
The script writes `figures/fig12.pdf` and `figures/fig12.png` under that
directory. Only sizes and schemes in the summary appear. Missing or failed
measurements within that selection leave gaps.

Keep the selected child directories (for example, `l20-scale-n8`) with the
parent when copying results. They contain the original worker records.

### Figure 13 layout

`bash AE/run_coding.sh` uses the first eight workers of the shared L20 build.
Figure 13 can run independently of Figure 12. With `AE/hosts.txt` present,
`--build` on either experiment repeats discovery and the shared build.
The study uses GPT-14B with TP8, PP8 and DP1. The group size
stays at eight. For each stripe, Concord reads the first k columns for data
and the next m for parity from `poa_n8.txt`. The sum k + m can be less than
eight. Each of the five layouts runs Save, SW and HW1 in order and reuses
its own checkpoint. SW and HW1 target all eight ranks on node0.

Use `--cluster` for a custom eight-node inventory. For a single layout,
`bash AE/run_coding.sh --k 2 --m 3` writes to
`AE/results/l20-fig13-k2-m3/`. Use that run ID for status and cleanup.

## Build and verification

Use `--dry-run` on an experiment command to inspect the plan without SSH,
compilation or GPU work. On L20, preview the candidate list offline, then
deploy and compile without training.

```bash
bash AE/build.sh --dry-run
bash AE/build.sh
```

The build covers the dataset helper, the Gemini2/3 extension, BasicEC,
ECCheck and Concord. The helper uses the selected Python headers. EC
extensions preload PyTorch to avoid shadowing by a local `torch.py`.
Gemini uses the local CUDA headers and libraries. Each worker compiles
for its own environment and can reuse matching builds.

The builder verifies the source digest, Python imports, data hashes,
GPU/HCA/GID/IP assignments and CPU sets. It records topology, memory
settings and optional diagnostics such as `rdma link`. It checks sysfs
and the native libraries even when optional diagnostic tools are unavailable.
An import check alone cannot verify recovery correctness.

`AE/build/<build-id>/` holds the source archive, `manifest.json` and per-worker
logs. `AE/build/latest.json` identifies the latest successful build. Select a
particular build with `--build-manifest` or use `--build` to compile before
training. Rebuild after changing the deployed source, sample configs or
analysis scripts. Runs and resumes recheck the environment and data.

For offline tests and an example plan, run the following from the repository root.

```bash
python -m unittest discover -s AE/tests -v
python AE/scripts/e2e.py --platform a800 --dry-run
```

These tests cover argument generation, failure roles, sampling, checkpoint
reuse, timing boundaries and path checks. GPU and RDMA behavior still require
hardware verification.

## Sampling and timing

The reviewer profiles use sequence length 1,024, micro-batch size 4, global
batch size 16, FP16 and Adam. Save runs for nine iterations per configuration.

| Iterations | Purpose |
| --- | --- |
| 1–2 | Warm up |
| 3–7 | Measure five saves, including packing, coding and communication, without writing checkpoint files |
| 8 | Write one checkpoint for all selected recovery modes |
| 9 | Finish the run |

Each recovery mode uses one `torchrun` job and five in-process recovery cycles.
When only recovery is requested, the controller prepares a checkpoint in two
iterations. There is no separate validation job. After the selected modes
succeed, the controller removes the checkpoint unless `--keep-checkpoints`
was supplied. Each new scheme or layout gets a separate checkpoint.

In-process recovery retains local metadata and files. The loader selects
recovery sources by failure role. The experiment excludes failure detection,
process restart, communicator reconstruction and complete physical memory loss.

### Measurement boundaries

| Field | Definition |
| --- | --- |
| `save_ready_s` | Native `e2e_s` window for D2H, communication and coding up to synchronous completion. Background parity can continue. |
| `iteration_with_save_s` | Figure 9 uses T + `save_ready_s`. |
| `recovery_s` | Per affected rank, combine network and coding, state reconstruction and state loading including H2D. Take the maximum across affected ranks. Concord HW uses the last-layer H2D event instead. |
| `wasted_time_s` | Figure 11 uses T + HW2 `recovery_s`. |
| `next_iteration_s` | Figure 16 measures the next training step including waits. After Save it excludes the next checkpoint. After HW1 it spans first-layer forward start through step end on recovering ranks. |
| `save_d2h_s`, `save_net_s`, `save_encode_s` | Native device-to-host, transfer and encoding timings |
| `recovery_net_s`, `recovery_decode_s`, `recovery_h2d_s` | Transfer, decoding and host-to-device timings from recovery events |

For Figures 9 and 11, the training-only job runs once per model with two warm-up
steps and five measured steps. Only this job synchronizes CUDA around the
measured `train_step`. T is the mean of the five per-step rank maxima. All
schemes for that model share T. The confidence intervals treat T as fixed.
A resume reuses completed baselines. SW/HW1-only runs, Piggyback, coding and
scalability skip this baseline.

Concord enables asynchronous parity by default. Save timing excludes workspace
allocation, registration and file writes. SW excludes file reads, buffer setup,
pinning and setup barriers. State loading includes the model and optimizer
`load_state_dict` calls, so its duration can exceed the DMA time. HW timing
starts after workspace initialization and preload. Concord records
`concord_model_h2d.model_h2d_done_s` when the last model layer reaches the GPU.
The observer reads the event later and uses the recorded timestamp.

Stage times can overlap. The H2D span can include pipeline gaps, and decoding
can report cumulative work. Use the end-to-end metric for elapsed time.
Missing stages stay blank. Setup diagnostics stay in the raw logs. Reports
require the native timing events for the core measurements. Older runs without
a training baseline retain their original definition in their results README.

## Results and troubleshooting

The controller refreshes the tables after each mode. Common files under
`AE/results/<run-id>/` include the following.

| File | Contents |
| --- | --- |
| `manifest.json` | Configuration, source and environment identity, case status and samples |
| `README.md` | Run-specific navigation and timing definitions |
| `samples.csv` | One row per cycle and metric, including failure records |
| `summary.csv` | Mean, standard deviation, Student's t 95% confidence interval and sample count |
| `training_baseline.csv` | Per-step training times and T for Figures 9 and 11 |
| `breakdown.csv` | Save and HW1 stages for Figure 15(a,b) |
| `fig16.csv` | Paired Piggyback results |
| `fig13.csv` | Means by coding layout |

Under `raw/<model-system>/<phase-operation-attempt>/`, inspect `jobs.json` for
launch arguments and environment. Each `nodeN/` contains `launch.log`,
`events-rank-*.jsonl` and `result-rank-*.json`. Rebuild tables offline with
`bash AE/report.sh --run-dir AE/results/a800-main` or the relevant run directory.
Reporting checks ranks and samples before computing statistics. Unsupported,
failed or incomplete cases have no mean. The plots use the measured results.

### Paper figures

`AE/plot.sh` uses Matplotlib to reproduce the layouts of the paper's final
Gnuplot scripts. Labels, axis limits and error bars come from the current
run. No original paper measurements or external Gnuplot installation are needed.

| Figure | Original plot scripts | AE measurements |
| --- | --- | --- |
| 9 | `save_iter.gp`, `save_e2e.gp` | Iteration including saving, then saving alone |
| 10 | `software_e2e.gp`, `hw_rtf.gp` | SW and HW1 recovery |
| 11 | `hw2_e2e.gp` | HW2 recovery and wasted time. A red cross marks an unsupported case. |
| 12 | `multi_nodes.gp` | Save, SW and HW1 on 4, 8 and 16 nodes |
| 13 | `concord_km.gp` | Fixed m = 2, then fixed k = 2 |
| 15(a,b) | `breakdown.gp` | The outline shows measured E2E time. The three bars show overlapping stages. |
| 16 | `piggyback.gp` | Save and HW1 with the corresponding next iterations, parity off and on |

Keep `summary.csv` beside `fig13.csv` and `fig16.csv` for 95% confidence
intervals. The compact tables alone give means only. Figure 15 omits error
bars. The AE runs do not measure the bandwidth sweep in Figure 14 or the
pipeline variants in Figure 15(c).

### Resume or reset

A failed job retains its logs and available checkpoint. Fix deployment errors
and repeat the same command with `--resume` to keep completed work. Use the same
run ID, code, environment, devices and selection. A retry creates a new attempt
directory and repeats the failed mode. Completed modes are skipped.

For a fresh run, use the [cleanup commands](README.md#if-an-experiment-fails)
on the original controller. Add `--dry-run` to preview. L20 cleanup checks the
remote workers over SSH. Cleanup verifies ownership, stops the controller and
remaining training processes, waits for exit, archives results and logs under
each repository's `AE/results/archive/<timestamp>/` and removes recorded
checkpoint generations, including retained checkpoints. On A800 it also
archives shared plots and removes matching limiter files. Other runs, builds
and input data remain in place.

If a worker goes offline, restore connectivity and retry cleanup. If the
controller cannot verify an old lock or process ownership, cleanup stops.
After `CLEANUP_COMPLETE`, restart without `--resume`. Use `--build` for the
first experiment after a source change, including a standalone Piggyback run.

For scalability, use `--run-id l20-scale` to include all child runs. The optional
four-node runs use `l20-main` and `l20-fig16`. `bash AE/cleanup.sh --platform l20 --all`
targets all four default L20 runs, including Figure 13. For custom inventories,
use `--cluster` and, for a combined reset, `--scale-cluster`.

## Optional L20 experiments

The reviewer workflow uses L20 for Figures 12 and 13. The following four-node
experiments are optional.

### Four-node E2E and Piggyback

On a new four-node deployment, copy `AE/configs/cluster.example.json` to
`AE/configs/cluster.local.json` and configure the four workers as described
in [L20 cluster setup](#l20-cluster-setup).

```bash
bash AE/run_e2e.sh --platform l20 --build
bash AE/run_piggyback.sh --platform l20
bash AE/plot.sh --platform l20 --main-dir AE/results/l20-main \
  --piggyback-dir AE/results/l20-fig16
```

Wait for `RUN_COMPLETE` after each experiment. The explicit plot inputs
select the four-node results for Figures 9–11, 15(a,b) and 16. The plots
appear under `AE/results/l20-figures/`. Without the four-node inputs,
`bash AE/plot.sh --platform l20` renders Figures 12 and 13 from the available
tables in `l20-scale/` and `l20-fig13/`, each in its own `figures/` directory.

The [four-node profile](configs/e2e.example.json) uses TP8, PP4 and DP1.
It runs Save, SW and HW1 on 10B, 14B and 20B, plus HW2 on 14B. Of 50
entries, Gemini2 HW2 is unsupported. The matrix has three training baselines,
15 Save jobs and 34 recovery jobs. With offset zero, ECCheck targets node1
for SW, node2 for HW1 and both for HW2. Consult `jobs.json` for failed ranks.

After a compatible build, use any of the following examples to select a
smaller run. The four-node smoke profile uses synthetic inputs and two
measured cycles. Its results are marked separately.

```bash
bash AE/run_e2e.sh --platform l20 --config AE/configs/smoke.json --run-id smoke-01
bash AE/run_e2e.sh --platform l20 --run-id saving-14b --experiments saving --models 14b
bash AE/run_e2e.sh --platform l20 --run-id recovery-14b \
  --experiments recovery --models 14b --schemes concord gemini2
```
