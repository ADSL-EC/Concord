"""Matplotlib port of Concord's final Gnuplot figures for measured AE tables."""
import math
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, MaxNLocator


STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 13, "axes.labelsize": 14, "legend.fontsize": 12,
    "axes.linewidth": .85, "xtick.direction": "in", "ytick.direction": "in",
    "hatch.linewidth": .85, "pdf.fonttype": 42, "axes.unicode_minus": False,
}
HATCH = {"gemini2": "+++", "gemini3": "xxx", "basic_ec": "///",
         "eccheck": "\\\\\\", "off": "+++"}
# save_iter, save_e2e, software_e2e, hw_rtf, hw2_e2e and piggyback.
AXES = {
    "Training iteration with save": ("Iteration Time (s)", "(a) Training iteration"),
    "Checkpoint saving": ("Saving Time (s)", "(b) Checkpoint saving"),
    "Software failure": ("Recovery Time (s)", "(a) Software-failure recovery"),
    "Single-node hardware failure": ("Recovery Time (s)", "(b) Hardware-failure recovery"),
    "Two-node recovery": ("Time (s)", "(a) 2-node recovery time"),
    "Wasted time": ("Time (s)", "(b) Wasted time"),
    "Single-node recovery": ("Recovery Time (s)", "(b) Hardware-failure recovery"),
    "Next iteration after saving": ("Next-iteration\nTime (s)", ""),
    "Next iteration after HW1": ("Next-iteration\nTime (s)", ""),
}


@contextmanager
def canvas(output, name, source, rows, cols, width, height, legend=True):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
        try:
            for ax in axes.flat:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                ax.tick_params(pad=6)
            yield fig, axes
            fig.text(.5, .055/height, f"Figure {int(name[3:])}  ·  {source}",
                     ha="center", va="bottom", fontsize=10, color="#454545")
            fig.tight_layout(rect=(0, .22/height, 1, 1-(.40 if legend else 0)/height),
                             pad=.65, h_pad=1.15, w_pad=1.)
            for ext in ("pdf", "png"):
                fig.savefig(output / f"{name}.{ext}", dpi=190)
            print("PLOTTED", output / name, "(pdf, png)")
        finally:
            plt.close(fig)


def bar_style(key, color):
    if key == "gemini2":
        return dict(facecolor=color, hatch=HATCH[key], edgecolor="white")
    if key in HATCH:
        return dict(facecolor="white", hatch=HATCH[key], edgecolor=color)
    return dict(facecolor=color, edgecolor="black")


def label_time(ax, x, top, value, rotate=False):
    # Subsecond simulation results need more precision than the paper's 1 s scale.
    precision = 1 if value >= 1 else 2 if value >= .1 else 3
    label = f"{value:.{precision}f}" if value else "0"
    if 0 < value < .001:
        label = f"{value:.2g}"
    ax.annotate(label, (x, top), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", rotation=90 if rotate else 0, fontsize=11)


def draw_missing(ax, x, status):
    if status == "N/A":
        ax.plot(x, .055, "x", color="#D50000", ms=9, mew=2.5, transform=ax.get_xaxis_transform())
    else:
        ax.text(x, .035, "missing", rotation=90, ha="center", va="bottom",
                fontsize=9, color="0.35", transform=ax.get_xaxis_transform())


def grouped(ax, panel, series, by_scheme=False):
    title, models, groups = panel
    ylabel, caption = AXES[title]
    step = 1 if by_scheme else 1 / (len(series) + 2)
    peak = 0
    for i, group in enumerate(groups):
        for j, (key, (_, color)) in enumerate(series.items()):
            x = j if by_scheme else i + (j - (len(series)-1)/2)*step
            value = group[j]
            if isinstance(value, str):
                draw_missing(ax, x, value)
                continue
            mean, margin = value
            peak = max(peak, mean+margin)
            style = bar_style(key, color)
            width = .56 if by_scheme else step*.98
            ax.bar(x, mean, width, linewidth=.6, **style)
            ax.bar(x, mean, width, fill=False, edgecolor="black", linewidth=.65)
            if margin:
                ax.errorbar(x, mean, yerr=margin, fmt="none", capsize=4, lw=1.1, color="black")
            label_time(ax, x, mean+margin, mean, rotate=not by_scheme)
    labels = [v[0] for v in series.values()] if by_scheme else ["GPT-"+m for m in models]
    ax.set_xticks(range(len(labels)), labels, rotation=25 if by_scheme else 0)
    ax.set_xlim(-.5, len(labels)-.5)
    ax.set_ylim(0, (peak or 1)*(1.25 if by_scheme else 1.45))
    ax.set_ylabel(ylabel)
    ax.set_xlabel(caption, labelpad=6)


def breakdown(ax, panel, series):
    """breakdown.gp overlays three stages inside the measured E2E outline."""
    title, stages, groups = panel
    saving = "D2H" in stages
    colors = {("D2H" if saving else "H2D"): "#D9D9D9", "Net": "#E69F00",
              ("Enc" if saving else "Dec"): "#009E73"}
    peak = 0
    for i, values in enumerate(zip(*groups)):
        times = dict(zip(stages, values))
        total = times["E2E"]
        if isinstance(total, str):
            draw_missing(ax, i, total)
            continue
        peak = max(peak, total[0])
        for j, (stage, color) in enumerate(colors.items()):
            x = i + (j-1)*.25
            value = times[stage]
            if isinstance(value, str):
                draw_missing(ax, x, value)
            else:
                peak = max(peak, value[0])
                ax.bar(x, value[0], .24, color=color, edgecolor="black", lw=.6)
        ax.bar(i, total[0], .75, facecolor="none", edgecolor="black", lw=1.05)
        # A stage can exceed the critical path. Keep the label on the E2E outline.
        center = times["Net"]
        offset = -.25 if not isinstance(center, str) and center[0] > total[0] else 0
        label_time(ax, i+offset, total[0], total[0])
    ax.set_xticks(range(len(series)), [v[0] for v in series.values()], rotation=15)
    ax.set_xlim(-.55, len(series)-.45)
    ax.set_ylim(0, (peak or 1)*1.4)
    ax.set_ylabel("Saving Time (s)" if saving else "Recovery Time (s)")
    ax.set_xlabel(title if saving else "(b) Hardware-failure recovery")
    ax.legend(handles=[Patch(facecolor=c, edgecolor="black", label=l)
                       for l, c in {"E2E": "none", **colors}.items()],
              loc="upper center", frameon=False, ncol=4, columnspacing=.9, handlelength=.8,
              handletextpad=.4, fontsize=11)


def draw_bars(output, name, panels, series, source):
    if name == "fig11":
        # hw2_e2e.gp labels the schemes on the x axis, with a cross for Gemini.
        models = list(dict.fromkeys(m for _, labels, _ in panels for m in labels))
        with canvas(output, name, source, len(models), len(panels), 5.2*len(panels),
                    3.65*len(models)+.45, legend=False) as (_, axes):
            for row, model in zip(axes, models):
                for ax, (title, labels, groups) in zip(row, panels):
                    group = groups[labels.index(model)] if model in labels else ["missing"]*len(series)
                    grouped(ax, (title, [model], [group]), series, by_scheme=True)
                    ax.set_title("GPT-"+model, fontsize=13)
        return
    if name == "fig15":
        with canvas(output, name, source, 1, len(panels), 5.65*len(panels), 4, legend=False) as (_, axes):
            for ax, panel in zip(axes.flat, panels):
                breakdown(ax, panel, series)
        return
    parity = name == "fig16"
    cols = 2 if parity else 1
    rows = len(panels)//cols
    with canvas(output, name, source, rows, cols, 10.2 if parity else 7.8, 3.1*rows+.72) as (fig, axes):
        for ax, panel in zip(axes.flat, panels):
            grouped(ax, panel, series)
            if parity:
                ax.set_xlabel("")
        if parity:
            for row, (title, _, _) in zip(axes, panels[::2]):
                caption = "(a) Checkpoint saving" if title == "Checkpoint saving" else "(b) Hardware-failure recovery"
                row[0].set_xlabel(caption, x=1.1, labelpad=7)
        handles = [Patch(label=label, **bar_style(key, c)) for key, (label, c) in series.items()]
        fig.legend(handles=handles, loc="upper center", frameon=False, ncol=len(handles),
                   columnspacing=1.15, handlelength=1, handletextpad=.45)


def draw_lines(output, name, panels, series, source):
    """multi_nodes.gp and concord_km.gp use categorical, equally spaced ticks."""
    scale = name == "fig12"
    with canvas(output, name, source, 1, len(panels), 12 if scale else 9.6, 4.25) as (fig, axes):
        for i, (ax, (title, labels, curves)) in enumerate(zip(axes.flat, panels)):
            for j, ((label, color, marker), curve) in enumerate(zip(series.values(), curves)):
                means = [value for value, _ in curve]
                xs = range(len(labels))
                if scale and len(labels) == 1:
                    # Separate the schemes within the single tick so equal times stay visible.
                    xs = [(j - (len(series)-1)/2)*.085]
                ax.plot(xs, means, marker=marker, markersize=9, linewidth=2.2,
                        label=label, color=color)
                for x, (mean, margin) in zip(xs, curve):
                    if math.isfinite(mean) and margin:
                        ax.errorbar(x, mean, margin, color="black", fmt="none", capsize=3, lw=.85, zorder=4)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_xlim(-.25, len(labels)-.75)
            ax.set_ylim(0, max(.001, ax.get_ylim()[1])*1.08)
            if not i or not scale:
                ax.set_ylabel("Time (s)")
            ax.set_xlabel(("# of Nodes\n" if scale else "") + title)
        if not scale:
            # The two coding panels share the (2, 2) point and the same scale.
            upper = max(ax.get_ylim()[1] for ax in axes.flat)
            for ax in axes.flat:
                ax.set_ylim(0, upper)
        if any(not math.isfinite(v[0]) for _, _, curves in panels for curve in curves for v in curve):
            fig.text(.99, .012, "Incomplete data", ha="right", va="bottom", fontsize=10)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=len(series),
                   frameon=False, columnspacing=1.4, handlelength=1.7, handletextpad=.5)
