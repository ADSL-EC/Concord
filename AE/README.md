# Concord Artifact Evaluation

**See the original paper:** [Concord paper (PDF)](Concord.pdf)

**Experiment recordings** · [A800 — E2E and Piggyback](https://drive.google.com/file/d/1gb_COk5rWv0usr3vKquf4O8wOlqzxZ1d/view?usp=drive_link) · [L20 — Scalability and coding parameters](https://drive.google.com/file/d/1HK5sx-ZuXXjOK-iE75vRXfnGYohAEKP2/view?usp=drive_link)

Both environments have the code, dependencies, inputs and configuration ready.
After login, run `cd /workspace/Megatron-LM` and follow the commands for that
platform. A800 builds with the first experiment. On L20, build once before
running either experiment.

| Where to run | Experiments | Paper figures |
| --- | --- | --- |
| [A800 container](#main-experiments-on-a800) | E2E, then Piggyback | 9–11, 15, 16 |
| [L20 control node](#scalability-and-coding-parameters-on-l20) | Scalability, then coding parameters | 12, 13 |

## Reviewer access

We will share one SSH private key for both A800 and L20 in a **HotCRP**
comment for artifact reviewers. Save it locally as `concord_ae` and run
`chmod 600 concord_ae` on Linux or macOS. Run the SSH commands below from
the directory containing the key.

### A800

```bash
ssh -o IdentitiesOnly=yes -i ./concord_ae -p 26222 root@182.43.57.115
```

On the first connection, verify the ED25519 host fingerprint before accepting it.

```text
SHA256:TcZYnE5psjolyTrC7sDwvU5NmnbaVAoG8SZZb/9MRfo
```

Once connected, follow the [A800 commands](#main-experiments-on-a800).

### L20

On the day of your scheduled evaluation, we will provide the designated
control node's public IP address and username in **HotCRP**. Replace
`USER` and `L20_IP` below with those values.

```bash
ssh -o IdentitiesOnly=yes -i ./concord_ae USER@L20_IP
```

Run both [L20 experiments](#scalability-and-coding-parameters-on-l20) on this node only. It launches
jobs and collects results over internal SSH. Keep the private key on your own computer.

## Running the experiments

**Wait for the final completion message and the shell prompt before continuing.**

- For the standalone L20 build, wait for `BUILD_COMPLETE`.
- For L20 scalability, wait for `SCALABILITY_COMPLETE`. Each node count prints
  its own `RUN_COMPLETE` while the sweep is in progress.
- For E2E, Piggyback and coding parameters, wait for `RUN_COMPLETE`.

The experiment completion messages include the results directory.
`CASE_COMPLETE` marks an intermediate step.

### If an experiment fails

If an experiment fails or hangs, run **only the matching command** from
`/workspace/Megatron-LM` on the same machine. For a hung job, open a second
SSH session. Cleanup stops the selected training processes, archives the
run's results and removes its checkpoints.

| Failed experiment | Cleanup command |
| --- | --- |
| A800 E2E | `bash AE/cleanup.sh --platform a800 --run-id a800-main` |
| A800 Piggyback | `bash AE/cleanup.sh --platform a800 --run-id a800-fig16` |
| L20 scalability (all selected sizes) | `bash AE/cleanup.sh --platform l20 --run-id l20-scale` |
| L20 coding parameters | `bash AE/cleanup.sh --platform l20 --run-id l20-fig13` |

Wait for `CLEANUP_COMPLETE`, then repeat the failed experiment command.
To reset both A800 experiments together, use `bash AE/cleanup.sh --platform a800 --all`.
To keep completed cases, skip cleanup and repeat the original command with
`--resume` and unchanged code and configuration.

## Main experiments on A800

Four GPUs on one A800 server simulate four nodes. Each logical node has an
80 Gbps checkpoint traffic limit in each direction. The scripts use GPT-2.7B
and select synthetic input automatically. Absolute times will differ from
the paper's multi-server measurements.

```bash
cd /workspace/Megatron-LM
bash AE/run_e2e.sh --platform a800 --build
bash AE/run_piggyback.sh --platform a800
bash AE/plot.sh --platform a800
```

Open **`AE/results/a800-figures/`** for the PDF and PNG plots.

| Figure | What to compare | Table under `AE/results/` |
| --- | --- | --- |
| 9 | Saving time and iteration time including saving | `a800-main/summary.csv` |
| 10 | Software (SW) and single-node hardware (HW1) recovery | `a800-main/summary.csv` |
| 11 | Two-node hardware recovery (HW2) and wasted time | `a800-main/summary.csv` |
| 15 | Stage timings from the same Save and HW1 jobs | `a800-main/breakdown.csv` |
| 16 | Save, HW1 and the following training step with asynchronous parity off and on | `a800-fig16/fig16.csv` |

**E2E** runs 19 cases across Gemini (`gemini2`), Gemini3, BasicEC, ECCheck and
Concord. Gemini2 has two replicas and cannot recover from two node failures.
E2E also measures the mean training-only step time T in `a800-main/training_baseline.csv`.
Figure 9 adds T to saving time. Figure 11 adds T to HW2 recovery time.

**Piggyback** reuses the E2E build. It runs Concord Save and HW1 with asynchronous
parity disabled, then enabled. A positive `reduction_pct` means that enabling
asynchronous parity reduced elapsed time. Figure 16 uses the measured next
step, which can overlap with recovery.

## Scalability and coding parameters on L20

Run these commands on the designated control node. Both experiments use GPT-14B
and indexed WikiText-en. The build reads the prepared `AE/hosts.txt`, detects
the available servers and prints the supported sizes under `L20_SCALES`.
Both experiments reuse the same worker list and compiled modules.

```bash
cd /workspace/Megatron-LM
bash AE/build.sh
bash AE/run_scalability.sh
bash AE/run_coding.sh
bash AE/plot.sh --platform l20
```

**Figure 12 · Scalability.** The default sweep runs all supported sizes
(4, 8 and 16). With eight servers it runs 4 and 8. Use
`bash AE/run_scalability.sh --nodes 8` for eight only, or `--nodes 4 8` for
both sizes on a larger cluster. With only four servers, skip the coding
command and plot Figure 12 with `bash AE/plot.sh --platform l20 --only scale`.
Open **`AE/results/l20-scale/figures/`** for
`fig12.pdf` and `fig12.png`. Each point shows `mean_s` for one node count
and scheme from `AE/results/l20-scale/summary.csv`.

| Panel | `operation` | `metric` |
| --- | --- | --- |
| 12(a) Checkpoint saving | `save` | `save_ready_s` |
| 12(b) Software recovery | `sw` | `recovery_s` |
| 12(c) Hardware recovery | `hw1` | `recovery_s` |

For ECCheck SW, one node per four-node group recovers. The `failed_node_count`
column records 1, 2 and 4 affected nodes at the three sizes.

**Figure 13 · Coding parameters.** Concord uses the first eight servers.
The five rows of `AE/results/l20-fig13/fig13.csv` give Save, SW and HW1 means.
Panel (a) fixes the parity block count m at 2 and varies the data block count
k over 2, 4 and 6. Panel (b) fixes k at 2 and varies m over 2, 3 and 4.
Both panels share the (2, 2) run. Open **`AE/results/l20-fig13/figures/`**
for `fig13.pdf` and `fig13.png`.

## Reading the results

Each run under `AE/results/` contains `samples.csv` for individual cycles,
`summary.csv` for statistics. Each reported mean uses five measurements.
Incomplete cases have no mean. For scalability, raw logs are in the per-size
run directories such as `AE/results/l20-scale-n4/raw/`. Other runs keep
`raw/` alongside the tables.

Saving measures the transfer and coding pipeline. Recovery runs in process
and includes network transfers, decoding, state reconstruction and host-to-device
copies. Concord HW recovery ends when the last model layer reaches the GPU.
The timings exclude setup, allocation, file I/O and process restart.
Overlapping stages cannot be summed to obtain elapsed time.

To check progress from a second session or regenerate tables, substitute the
desired run directory in these commands.

```bash
bash AE/status.sh --run-dir AE/results/a800-main
bash AE/report.sh --run-dir AE/results/a800-main
```
