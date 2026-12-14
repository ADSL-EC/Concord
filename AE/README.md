# Concord Artifact Evaluation

Use `run_e2e.sh` for saving and recovery on either platform. Use `run_scalability.sh` for L20 scaling. Choose one row, configure the inventory in its guide, then run the command from the repository root.

| Experiment | Build and run | Default result directory |
| --- | --- | --- |
| [A800 main](A800_SINGLE.md) · 2.7B on four GPUs simulating four nodes | `bash AE/run_e2e.sh --platform a800 --build` | `AE/results/a800-main/` |
| [L20 main](AE_INSTRUCTION.md) · 10B, 14B and 20B on four servers | `bash AE/run_e2e.sh --platform l20 --build` | `AE/results/l20-main/` |
| [L20 scalability](AE_INSTRUCTION.md#exp4-node-scalability--figure-12) · 14B on 4, 8 and 16 servers | `bash AE/run_scalability.sh --build` | `AE/results/l20-scale/` |

Add `--dry-run` to preview any command without building, connecting to workers or using GPUs. Add `--mock-data` to an E2E command for a synthetic smoke test.

## Results

Open `summary.csv` for averages, `samples.csv` for individual measurements and `breakdown.csv` for stage timings. Compare the A800 simulation and L20 measurements separately.

`--run-id` is an optional name for a run and its result directory. It does not select the model. To repeat an experiment, choose a new name such as `--run-id a800-repeat`. To continue an interrupted run, use the same command with `--resume`.

[Configuration and timing details](AE_DETAILS.md) · [Artifact appendix](artifact_appendix.tex)
