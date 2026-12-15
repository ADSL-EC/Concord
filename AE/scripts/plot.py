"""Plot Concord measurements without launching any workers."""
import argparse
import csv
import math
import sys

from common import FIG13_LAYOUTS, ROOT, repo_path


SCHEMES = {
    "gemini2": ("Gemini2", "#526477"), "gemini3": ("Gemini3", "#538BC4"),
    "basic_ec": ("BasicEC", "#E3AB42"), "eccheck": ("ECCheck", "#8672B4"),
    "concord": ("Concord", "#00796B"),
}
MODES = {"off": ("Async parity off", "#65778B"), "on": ("Async parity on", "#00796B")}
SCALE_SERIES = {
    "gemini2": ("Gemini", "#929292", "o"),
    "gemini3": ("Gemini3", "#0072B2", "s"),
    "basic_ec": ("BasicEC", "#E69F00", "^"),
    "eccheck": ("ECCheck", "#009E73", "v"),
    "concord": ("Concord", "#D55E00", "D"),
}
SCALE_PANELS = {
    "save": ("save_ready_s", "(a) Checkpoint saving"),
    "sw": ("recovery_s", "(b) Software-failure recovery"),
    "hw1": ("recovery_s", "(c) Hardware-failure recovery"),
}
SCALE_NODES = (4, 8, 16)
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
    path = directory / {"main": "summary.csv", "piggyback": "fig16.csv",
                        "scale": "summary.csv", "coding": "fig13.csv"}[kind]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No observations in {path}")
    tags = {(r["platform"].lower(), r["simulation"], r["smoke"], r["nodes"]) for r in rows}
    if kind == "scale":
        if (platform not in (None, "l20") or len({tag[:3] for tag in tags}) != 1
                or any(r["platform"].lower() != "l20" or r["simulation"].lower() != "false"
                       or r["figure"] != "fig12" or r["model"] != "14b"
                       or int(r["nodes"]) not in SCALE_NODES for r in rows)):
            raise ValueError(f"Expected Figure 12 L20 GPT-14B results on 4, 8 or 16 nodes in {path}")
        return rows
    if kind == "coding":
        if (len(tags) != 1 or platform not in (None, "l20")
                or any(r["nodes"] != "8" or r["platform"].lower() != "l20" or r["model"] != "14b"
                       or r["simulation"].lower() != "false" for r in rows)):
            raise ValueError(f"Expected eight-node L20 GPT-14B results in {path}")
        return rows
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


def scale_points(rows):
    """Select E2E means only. A missing node count must break the line."""
    points = {}
    for row in rows:
        op, scheme = row["operation"], row["scheme"]
        if op not in SCALE_PANELS or scheme not in SCALE_SERIES:
            raise ValueError(f"Unexpected Figure 12 operation or scheme: {op}, {scheme}")
        if row["metric"] != SCALE_PANELS[op][0]:
            continue
        key = op, scheme, int(row["nodes"])
        if key in points:
            raise ValueError(f"Duplicate Figure 12 measurement {key}")
        result = measure(row)
        points[key] = math.nan if isinstance(result, str) else result[0]
    if not points:
        raise ValueError("No Figure 12 saving or recovery metrics")
    return points


def render_scale(rows, output, plt):
    points = scale_points(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    try:
        for ax, (op, (_, title)) in zip(axes, SCALE_PANELS.items()):
            for scheme, (label, color, marker) in SCALE_SERIES.items():
                values = [points.get((op, scheme, n), math.nan) for n in SCALE_NODES]
                ax.plot(range(len(SCALE_NODES)), values, color=color, marker=marker,
                        label=label, linewidth=1.9, markersize=7, markeredgewidth=.6,
                        markeredgecolor="white")
            ax.set_xticks(range(len(SCALE_NODES)), SCALE_NODES)
            ax.set_xlim(-.22, len(SCALE_NODES)-.78)
            ax.set_ylim(0, ax.get_ylim()[1]*1.08)
            ax.set_xlabel("Number of nodes")
            ax.set_ylabel("Time (s)")
            ax.set_title(title, fontsize=11, pad=10)
            ax.grid(axis="y", color="#DEE5EB")
            ax.spines[["top", "right"]].set_visible(False)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
                   ncol=len(SCALE_SERIES), frameon=False)
        title = "Figure 12    /    Scalability · GPT-14B · L20"
        if rows[0]["smoke"].lower() == "true":
            title += " · synthetic data"
        total = len(SCALE_PANELS) * len(SCALE_SERIES) * len(SCALE_NODES)
        count = sum(math.isfinite(v) for v in points.values())
        if count < total:
            title += f" · {count}/{total} measurements available"
        fig.suptitle(title)
        fig.tight_layout(rect=(0, .10, 1, .95))
        for ext in ("pdf", "png"):
            fig.savefig(output / ("fig12."+ext), dpi=170)
        print("PLOTTED", output / "fig12", "(pdf, png)")
    finally:
        plt.close(fig)


def render_coding(rows, output, plt):
    points = {}
    for row in rows:
        key = int(row["coding_k"]), int(row["coding_m"])
        if key in points or key not in FIG13_LAYOUTS:
            raise ValueError(f"Duplicate or unexpected coding layout {key}")
        points[key] = row
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    try:
        for ax, panel, title in zip(axes, ([(2,2), (4,2), (6,2)], [(2,2), (2,3), (2,4)]),
                                    ("(a) Fixed m = 2", "(b) Fixed k = 2")):
            for op, label, color, marker in (("save", "Saving", "#0072B2", "s"),
                                            ("sw", "Software failure recovery", "#E69F00", "^"),
                                            ("hw1", "Hardware failure recovery", "#D55E00", "D")):
                values = []
                for key in panel:
                    row = points.get(key, {})
                    if row.get(op+"_status") != "completed":
                        values.append(math.nan)
                        continue
                    value = float(row[op+"_s"])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("Invalid Figure 13 timing")
                    values.append(value)
                ax.plot(range(3), values, color=color, marker=marker, label=label, linewidth=2)
            ax.set_xticks(range(3), [f"k={k}" if ax is axes[0] else f"m={m}" for k, m in panel])
            ax.set_xlim(-.25, 2.25)
            ax.set_title(title)
            ax.grid(axis="y", color="#DEE5EB")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel("Time (s)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        tag = " · synthetic data" if rows[0]["smoke"].lower() == "true" else ""
        fig.suptitle("Figure 13    /    Concord · GPT-14B · 8 L20 nodes" + tag)
        fig.tight_layout(rect=(0, .1, 1, .95))
        for ext in ("pdf", "png"):
            fig.savefig(output / ("fig13."+ext), dpi=170)
        print("PLOTTED", output / "fig13", "(pdf, png)")
    finally:
        plt.close(fig)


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
    if kind == "scale":
        return render_scale(rows, output, plt)
    if kind == "coding":
        return render_coding(rows, output, plt)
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
    p.add_argument("--scale-dir", help="L20 Figure 12 parent run directory")
    p.add_argument("--coding-dir", help="L20 Figure 13 run directory")
    p.add_argument("--output-dir", help="Override the destination for all selected figures")
    p.add_argument("--only", choices=("main", "piggyback", "scale", "coding"),
                   help="Default: E2E and Piggyback on A800, scalability and coding on L20")
    args = p.parse_args()
    root = ROOT / "AE/results"
    four_node = args.main_dir or args.piggyback_dir or args.only in ("main", "piggyback")
    supplement = args.scale_dir or args.coding_dir or args.only in ("scale", "coding")
    if supplement and (args.platform != "l20" or four_node):
        p.error("Figures 12 and 13 require --platform l20 without four-node inputs")
    output = repo_path(args.output_dir) if args.output_dir else None
    if args.platform == "l20" and not four_node:
        custom = {"scale": args.scale_dir, "coding": args.coding_dir}
        paths = {"scale": root / "l20-scale", "coding": root / "l20-fig13"}
        if any(custom.values()):
            paths = {k: repo_path(d) for k, d in custom.items() if d}
            if args.only and set(paths) != {args.only}:
                p.error("--only must match the supplied L20 run directory")
        elif not args.only:
            # Allow plotting after either experiment without requiring the other.
            tables = {"scale": "summary.csv", "coding": "fig13.csv"}
            for kind, table in tables.items():
                if not (paths[kind] / table).is_file():
                    print("Skipping missing table", paths.pop(kind) / table, file=sys.stderr)
            if not paths:
                p.error("No L20 scalability or coding tables found")
    else:
        paths = {"main": repo_path(args.main_dir) if args.main_dir else root / (args.platform+"-main"),
                 "piggyback": repo_path(args.piggyback_dir) if args.piggyback_dir else root / (args.platform+"-fig16")}
        output = output or root / (args.platform+"-figures")
    try:
        runs = {k: read_rows(d, k, args.platform) for k, d in paths.items() if not args.only or k == args.only}
        for k, rows in runs.items():
            render(rows, k, output or paths[k] / "figures")
    except ImportError as exc:
        p.error(f"{exc}. Install the packages in AE/requirements-analysis.txt")
    except FileNotFoundError as exc:
        p.error(f"Missing {exc.filename}. Check the run directories or choose a run with --only.")
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
