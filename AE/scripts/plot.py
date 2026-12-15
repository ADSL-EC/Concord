"""Plot the saved four-node Concord measurements without launching any workers."""
import argparse
import csv
import math

from common import ROOT, repo_path


SCHEMES = {
    "gemini2": ("Gemini2", "#526477"), "gemini3": ("Gemini3", "#538BC4"),
    "basic_ec": ("BasicEC", "#E3AB42"), "eccheck": ("ECCheck", "#8672B4"),
    "concord": ("Concord", "#00796B"),
}
MODES = {"off": ("Async parity off", "#65778B"), "on": ("Async parity on", "#00796B")}
PANELS = {
    "fig09": [("save", "iteration_with_save_s", "Training iteration with save"),
              ("save", "save_ready_s", "Checkpoint saving")],
    "fig10": [("sw", "recovery_s", "Software failure"),
              ("hw1", "recovery_s", "Single-node hardware failure")],
    "fig11": [("hw2", "recovery_s", "Two-node recovery"),
              ("hw2", "wasted_time_s", "Wasted time")],
}
STAGES = {
    "save": [("save_d2h_s", "D2H"), ("save_encode_s", "Enc"), ("save_net_s", "Net"), ("save_ready_s", "E2E")],
    "hw1": [("recovery_net_s", "Net"), ("recovery_decode_s", "Dec"), ("recovery_h2d_s", "H2D"), ("recovery_s", "E2E")],
}


def read_rows(directory, kind, platform=None):
    path = directory / ("summary.csv" if kind == "main" else "fig16.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No observations in {path}")
    tags = {(r["platform"].lower(), r["simulation"], r["smoke"], r["nodes"]) for r in rows}
    if len(tags) != 1 or rows[0]["nodes"] != "4" or (platform and rows[0]["platform"].lower() != platform):
        raise ValueError(f"Expected one four-node platform and data mode in {path}")
    if kind == "main" and any(r["figure"] not in PANELS for r in rows):
        raise ValueError(f"Expected main E2E measurements in {path}")
    return rows


def measure(row, prefix="", errors=False):
    """Keep zero-valued measurements distinct from missing or unsupported cases."""
    status = row.get(prefix+"status")
    if status != "completed":
        return "N/A" if status == "unsupported" else "missing"
    value = float(row[prefix+"mean_s"])
    margin = float(row["ci95_high_s"]) - value if errors else 0.0
    if not all(math.isfinite(x) and x >= 0 for x in (value, margin)):
        raise ValueError("Invalid timing or confidence interval")
    return value, margin


def model_name(model):
    return model.upper().replace("P", ".")


def main_panels(rows):
    models = list(dict.fromkeys(r["model"] for r in rows))
    series = {k: v for k, v in SCHEMES.items() if any(r["scheme"] == k for r in rows)}
    index = {}
    for row in rows:
        key = row["model"], row["operation"], row["metric"], row["scheme"]
        if key in index or row["scheme"] not in SCHEMES:
            raise ValueError(f"Duplicate measurement or unknown scheme {key}")
        index[key] = row
    for name, specs in PANELS.items():
        panels = []
        for op, metric, title in specs:
            selected = [m for m in models if any((m, op, metric, s) in index for s in series)]
            if selected:
                panels.append((title, [model_name(m) for m in selected],
                    [[measure(index.get((m, op, metric, s), {}), errors=True) for s in series] for m in selected]))
        if panels:
            yield name, "95% confidence intervals", panels, series

    # The summary already contains per-stage means from the same cycles as
    # breakdown.csv. Never add the overlapping stages to estimate E2E.
    candidates = [m for m in models if any(r["model"] == m and r["operation"] in STAGES for r in rows)]
    if not candidates:
        return
    model = "14b" if "14b" in candidates else candidates[0]
    panels = []
    for op, stages in STAGES.items():
        if not any(r["model"] == model and r["operation"] == op for r in rows):
            continue
        title = "(a) Checkpoint saving" if op == "save" else "(b) Single-node recovery"
        values = []
        for metric, _ in stages:
            group = []
            for scheme in series:
                total = index.get((model, op, stages[-1][0], scheme), {})
                row = index.get((model, op, metric, scheme), {})
                complete = total.get("status") == "completed" and row.get("n") == total.get("n")
                group.append(measure(row if complete else {}))
            values.append(group)
        panels.append((title, [label for _, label in stages], values))
    yield "fig15", model_name(model)+"  /  overlapping stages", panels, series


def parity_panels(rows):
    models = list(dict.fromkeys(r["model"] for r in rows))
    index = {(r["model"], r["operation"], r["metric"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate Piggyback measurements")
    panels = []
    for op, metric, title in (("save", "save_ready_s", "Checkpoint saving"),
                               ("hw1", "recovery_s", "Single-node recovery")):
        if any(r["operation"] == op for r in rows):
            for key, label in ((metric, title), ("next_iteration_s", "Next iteration after "+("saving" if op == "save" else "HW1"))):
                panels.append((label, [model_name(m) for m in models],
                    [[measure(index.get((m, op, key), {}), mode+"_") for mode in MODES] for m in models]))
    if not panels:
        raise ValueError("No Save or HW1 Piggyback measurements")
    yield "fig16", "Concord  /  Piggyback", panels, MODES


def render(rows, kind, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    first = rows[0]
    source = first["platform"]
    if first["simulation"].lower() == "true":
        source += " single-host simulation"
    if first["smoke"].lower() == "true":
        source += "  /  synthetic data"
    output.mkdir(parents=True, exist_ok=True)
    for name, note, panels, series in (main_panels(rows) if kind == "main" else parity_panels(rows)):
        width = 0.80 / len(series)
        ncols = min(2, len(panels))
        nrows = len(panels) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(max(9.5, 6.2*ncols), 3.65*nrows+1), squeeze=False)
        try:
            for ax, (title, labels, groups) in zip(axes.flat, panels):
                for i, group in enumerate(groups):
                    for j, (value, (_, color)) in enumerate(zip(group, series.values())):
                        x = i - 0.4 + width*(j+0.5)
                        if isinstance(value, str):
                            ax.text(x, .035, value, transform=ax.get_xaxis_transform(), rotation=90,
                                    ha="center", va="bottom", fontsize=8, color="#556173")
                            continue
                        mean, margin = value
                        ax.bar(x, mean, width*.91, color=color, yerr=margin or None,
                               capsize=2, error_kw={"elinewidth": 1, "ecolor": "#263642"})
                        if len(group)*len(groups) <= 7 or mean == 0:
                            ax.annotate(f"{mean:.3f}" if mean else "0", (x, mean+margin),
                                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
                ax.set_xticks(range(len(labels)), labels)
                ax.set_xlim(-.52, len(labels)-.48)
                ax.set_ylim(0, ax.get_ylim()[1]*1.15)
                ax.set_ylabel("Time (s)")
                ax.set_title(title, loc="left", fontweight="bold", pad=11)
                ax.grid(axis="y", color="#DEE5EB")
                ax.set_axisbelow(True)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
            fig.suptitle(f"Figure {int(name[3:])}    /    {source}    /    {note}", fontsize=11, color="#394959")
            fig.legend(handles=[Patch(color=c, label=l) for l, c in series.values()],
                       loc="lower center", ncol=len(series), frameon=False)
            fig.tight_layout(rect=(0, .12/nrows, 1, .96), h_pad=2, w_pad=2)
            for ext in ("pdf", "png"):
                fig.savefig(output / (name+"."+ext), dpi=170)
            print("PLOTTED", output / name, "(pdf, png)")
        finally:
            plt.close(fig)


def render_run(directory, kind):
    """Compatibility path for report.sh --plots on one run."""
    render(read_rows(directory, kind), kind, directory / "figures")


def main():
    p = argparse.ArgumentParser(prog="bash AE/plot.sh", description=__doc__)
    p.add_argument("--platform", type=str.lower, choices=("a800", "l20"), required=True)
    p.add_argument("--main-dir", help="E2E run directory for a custom run ID")
    p.add_argument("--piggyback-dir", help="Piggyback run directory for a custom run ID")
    p.add_argument("--output-dir", help="Destination (default AE/results/<platform>-figures)")
    p.add_argument("--only", choices=("main", "piggyback"), help="Plot just one experiment")
    args = p.parse_args()
    root = ROOT / "AE/results"
    paths = {"main": repo_path(args.main_dir) if args.main_dir else root / (args.platform+"-main"),
             "piggyback": repo_path(args.piggyback_dir) if args.piggyback_dir else root / (args.platform+"-fig16")}
    output = repo_path(args.output_dir) if args.output_dir else root / (args.platform+"-figures")
    try:
        runs = {k: read_rows(d, k, args.platform) for k, d in paths.items() if not args.only or k == args.only}
        for k, rows in runs.items():
            render(rows, k, output)
    except ImportError as exc:
        p.error(f"{exc}. Install the packages in AE/requirements-analysis.txt")
    except FileNotFoundError as exc:
        p.error(f"Missing {exc.filename}. Check the run directories or use --only main or --only piggyback.")
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
