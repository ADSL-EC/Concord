# Concord Artifact Evaluation

## Run the three steps

Follow the [SSH login instructions](AE_INSTRUCTION.md#reviewer-access) for A800 and L20.
Both use the same private key, which we will share in a **HotCRP** comment.
For L20, log in only to the designated control node. We will provide its
public IP address on the day of your evaluation.

For your own hardware, configure the [A800 host](A800_SINGLE.md#configure-the-host)
or the [L20 cluster](AE_INSTRUCTION.md#cluster-setup-and-access). Install Matplotlib
on the plotting machine with `python3 -m pip install -r AE/requirements-analysis.txt`.

In the prepared A800 container, run these commands in order. Wait for
`RUN_COMPLETE` after each experiment before starting the next command.

```bash
cd /workspace/Megatron-LM
bash AE/run_e2e.sh --platform a800 --build --mock-data
bash AE/run_piggyback.sh --platform a800 --mock-data
bash AE/plot.sh --platform a800
```

The A800 demo uses synthetic input. For four L20 servers with indexed data,
run from your checkout, replace `a800` with `l20` and omit both `--mock-data` flags.
Piggyback reuses the latest compatible build. Add `--build` to run it independently.
Add `--dry-run` to either experiment command to preview the plan without GPUs or SSH.

| Step | Output under `AE/results/` | Contents |
| --- | --- | --- |
| E2E | `a800-main/` or `l20-main/` | Saving and recovery for five schemes |
| [Piggyback](AE_INSTRUCTION.md#figure-16) | `a800-fig16/` or `l20-fig16/` | Concord with async parity off and on |
| Plot | `a800-figures/` or `l20-figures/` | PDF and PNG for Figures 9–11, 15(a,b) and 16 |

## Results

Both experiments save `samples.csv` and `summary.csv`. E2E also writes `breakdown.csv` and Piggyback writes `fig16.csv`.
E2E measures training alone once per model. All schemes share the mean in `training_baseline.csv` for Figures 9 and 11. Figure 16 uses the actual next iteration.
The plot command reads the main `summary.csv` and Piggyback `fig16.csv` and generates all five figures.

Use `--run-id` for a new run name or `--resume` to continue an interrupted run. For custom names, pass the result directories to `plot.sh` with `--main-dir` and `--piggyback-dir`.

## Stop and reset experiments

Run one command on the original Linux controller. Add `--dry-run` to preview.

```bash
bash AE/cleanup.sh --platform a800 --all   # Main and Piggyback
bash AE/cleanup.sh --platform l20 --all    # Main, Piggyback and Scalability
```

Cleanup stops the selected training jobs, removes their recorded checkpoints
and moves logs, results and figures to timestamped archives. To reset one
experiment, replace `--all` with `--run-id l20-main` or the original run ID.
Use `--resume` before cleanup if you want to continue a run.

## L20 scalability

Run [Figure 12](AE_INSTRUCTION.md#exp4-node-scalability--figure-12) separately with `bash AE/run_scalability.sh --build`. It writes 4/8/16-node tables to `AE/results/l20-scale/`.

[Configuration and timing details](AE_DETAILS.md) · [Artifact appendix](artifact_appendix.tex)
