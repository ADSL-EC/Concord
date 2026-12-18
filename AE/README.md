# Concord Artifact Evaluation

**See the original paper:** [Concord paper (PDF)](Concord.pdf)

**Experiment recordings** · [A800 — E2E and Piggyback](https://drive.google.com/file/d/1gb_COk5rWv0usr3vKquf4O8wOlqzxZ1d/view?usp=drive_link) · [L20 — Scalability and coding parameters](https://drive.google.com/file/d/1HK5sx-ZuXXjOK-iE75vRXfnGYohAEKP2/view?usp=drive_link)

Both environments have the code, dependencies, inputs and configuration ready.
After login, run `cd /workspace/Megatron-LM` and follow the commands for that
platform. A800 builds with the first experiment. On L20, build once before
running either experiment.

| Where to run | Experiments | Paper figures | Estimated runtime |
| --- | --- | --- | --- |
| [A800 container](#main-experiments-on-a800) | E2E, then Piggyback | 9–11, 15, 16 | 50 min (40 min for E2E + 10 min for Piggyback) |
| [L20 control node](#scalability-and-coding-parameters-on-l20) | Scalability, then coding parameters | 12, 13 | 1 h 40 min with eight servers |

The L20 estimate covers the four- and eight-node runs for Figure 12 and
all five configurations for Figure 13. A 16-node run takes additional time.

## Reviewer access

**Please leave a HotCRP comment when you start using a platform and another
when you finish.** Mention which platform you are using (A800 or L20) so
other reviewers know when it is available.

We will share one SSH private key for both A800 (our lab machine) and L20
(we rent from Alibaba Cloud and provide as needed) in a **HotCRP** comment
for artifact reviewers. Save it locally as `concord_ae` and run
`chmod 600 concord_ae` on Linux or macOS. Run the SSH commands below from
the directory containing the key.

After logging in, start a terminal session with `tmux new -s ae` and run
the commands for your platform inside it. If SSH disconnects, the experiment
keeps running. Log back in to the same machine and run `tmux attach -t ae`
to return to the session. To detach intentionally, press `Ctrl+b`, then `d`.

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

Open **`AE/results/a800-figures/`** for your PNG and PDF plots. Compare them
with the reference run below. Select any plot to open its PDF.

| Experiment | Reference plots | Tables under `AE/results/` |
| --- | --- | --- |
| E2E | [Fig. 9](#figure-9-checkpoint-saving), [Fig. 10](#figure-10-single-failure-recovery), [Fig. 11](#figure-11-two-node-recovery) | `a800-main/summary.csv`, `a800-main/training_baseline.csv` |
| E2E breakdown | [Fig. 15](#figure-15-stage-timings) | `a800-main/breakdown.csv` |
| Piggyback | [Fig. 16](#figure-16-asynchronous-parity) | `a800-fig16/fig16.csv` |

### E2E results

E2E runs 19 cases across Gemini (`gemini2`), Gemini3, BasicEC, ECCheck and
Concord. It also measures the mean training-only step time *T* separately.

#### Figure 9. Checkpoint saving

Panel (a) shows iteration time, calculated by adding *T* to the checkpoint
saving time in panel (b).

[![Figure 9. Training iteration and checkpoint saving times for five schemes on A800](figures/a800/fig09.png)](figures/a800/fig09.pdf)

#### Figure 10. Single failure recovery

Panel (a) compares recovery times after a software failure (SW). Panel (b)
shows recovery times after a single-node hardware failure (HW1).

[![Figure 10. Software and single-node hardware recovery times on A800](figures/a800/fig10.png)](figures/a800/fig10.pdf)

#### Figure 11. Two-node recovery

Panel (a) shows recovery after two node failures (HW2). Panel (b) adds *T*
to obtain wasted time. The red crosses mark Gemini's two-replica configuration,
which cannot recover from both failures.

[![Figure 11. Two-node recovery time and wasted time on A800](figures/a800/fig11.png)](figures/a800/fig11.pdf)

#### Figure 15. Stage timings

The outlines show end-to-end times from the same Save and HW1 runs.
The colored bars show the durations of individual stages, which can overlap.

[![Figure 15. Data copies, network transfer and coding within saving and recovery on A800](figures/a800/fig15.png)](figures/a800/fig15.pdf)

### Piggyback results

#### Figure 16. Asynchronous parity

Piggyback reuses the E2E build and runs Concord with asynchronous parity
off, then on. Each row compares the operation and the following training
step. A positive `reduction_pct` in the CSV indicates a shorter time.

[![Figure 16. Concord saving, hardware recovery and next-iteration times with piggyback off and on](figures/a800/fig16.png)](figures/a800/fig16.pdf)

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

The default sweep runs all supported sizes
(4, 8 and 16). With eight servers it runs 4 and 8. Use
`bash AE/run_scalability.sh --nodes 8` for eight only, or `--nodes 4 8` for
both sizes on a larger cluster. With only four servers, skip the coding
command and plot Figure 12 with `bash AE/plot.sh --platform l20 --only scale`.

Select either reference plot below to open its PDF.

| Experiment | Reference plot | Table under `AE/results/` | Plot directory under `AE/results/` |
| --- | --- | --- | --- |
| Scalability | [Fig. 12](#figure-12-scalability) | `l20-scale/summary.csv` | `l20-scale/figures/` |
| Coding parameters | [Fig. 13](#figure-13-coding-parameters) | `l20-fig13/fig13.csv` | `l20-fig13/figures/` |

### Figure 12. Scalability

The reference run used four and eight L20 servers. Each point shows
`mean_s` for one scheme and node count.

[![Figure 12. Checkpoint saving, software recovery and single-node hardware recovery for five schemes on four and eight L20 servers](figures/l20/fig12.png)](figures/l20/fig12.pdf)

For the eight-node Concord HW1 point, we repaired checkpoint parity before
rerunning recovery. The reported time excludes that one-time repair.

| Panel | `operation` | `metric` |
| --- | --- | --- |
| 12(a) Checkpoint saving | `save` | `save_ready_s` |
| 12(b) Software recovery | `sw` | `recovery_s` |
| 12(c) Hardware recovery | `hw1` | `recovery_s` |

For ECCheck SW, one node per four-node group recovers. The `failed_node_count`
column records 1, 2 and 4 affected nodes at the three sizes.

### Figure 13. Coding parameters

Concord uses the first eight servers. Panel (a) fixes the parity block count
*m* at 2 and varies the data block count *k* over 2, 4 and 6. Panel (b) fixes
*k* at 2 and varies *m* over 2, 3 and 4. Both panels share the (2, 2) run.

[![Figure 13. Concord saving and recovery times for five coding configurations on eight L20 servers](figures/l20/fig13.png)](figures/l20/fig13.pdf)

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
