"""Plot Concord measurements without launching any workers."""
import argparse
import csv
import math
import sys

from common import FIG13_LAYOUTS, ROOT, repo_path


# Series order and palette follow concord_final/{save_iter,multi_nodes}.gp.
SCHEMES = {
    "gemini2": ("Gemini", "#999999"), "gemini3": ("Gemini3", "#0072B2"),
    "basic_ec": ("BasicEC", "#E69F00"), "eccheck": ("ECCheck", "#009E73"),
    "concord": ("Concord", "#D55E00"),
}
MODES = {"off": ("w/o piggyback", "#F8D99A"), "on": ("w piggyback", "#D55E00")}
SCALE_PANELS = {
    "save": ("save_ready_s", "(a) Checkpoint saving"),
    "sw": ("recovery_s", "(b) Software-failure recovery"),
    "hw1": ("recovery_s", "(c) Hardware-failure recovery"),
}
SCALE_NODES = (4, 8, 16)
CODING_SERIES = {
    "save": ("Saving", "#0072B2", "s"),
    "sw": ("Software Failure Recovery", "#E69F00", "^"),
    "hw1": ("Hardware Failure Recovery", "#D55E00", "D"),
}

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


def add_intervals(directory, rows, kind):
    """The compact Fig. 13/16 tables omit CIs. Match the same run's summary by key."""
    path = directory / "summary.csv"
    if not path.is_file():
        return

    def key(row, operation, metric, mode=""):
        tags = tuple(row[k] for k in ("platform", "simulation", "smoke", "nodes", "model"))
        layout = (row["coding_k"], row["coding_m"]) if kind == "coding" else ()
        return tags + layout + (operation, metric, mode)

    summary = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "completed" or row["scheme"] != "concord":
                continue
            k = key(row, row["operation"], row["metric"], row.get("async_parity", ""))
            if k in summary:
                raise ValueError(f"Duplicate measurement in {path}: {k}")
            summary[k] = row
    for row in rows:
        if kind == "coding":
            fields = [(op, key(row, op, metric), op+"_s") for op, (metric, _) in SCALE_PANELS.items()]
        else:
            fields = [(mode, key(row, row["operation"], row["metric"], mode), mode+"_mean_s")
                      for mode in MODES]
        for prefix, k, field in fields:
            source = summary.get(k)
            if row.get(prefix+"_status") != "completed" or not source or not source.get("ci95_high_s"):
                continue
            if not math.isclose(float(source["mean_s"]), float(row[field])):
                raise ValueError(f"Mean differs from {path}: {k}")
            row[prefix+"_ci95_high_s"] = source["ci95_high_s"]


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
        add_intervals(directory, rows, kind)
        return rows
    if len(tags) != 1 or rows[0]["nodes"] != "4" or (platform and rows[0]["platform"].lower() != platform):
        raise ValueError(f"Expected one four-node platform and data mode in {path}")
    if kind == "main" and any(r["figure"] not in PANELS for r in rows):
        raise ValueError(f"Expected main E2E measurements in {path}")
    if kind == "piggyback":
        add_intervals(directory, rows, kind)
    return rows


def measure(row, prefix="", errors=False, field="mean_s"):
    """Keep zero-valued measurements distinct from missing or unsupported cases."""
    status = row.get(prefix+"status")
    if status != "completed":
        return "N/A" if status == "unsupported" else "missing"
    value = float(row[prefix+field])
    high = row.get(prefix+"ci95_high_s")
    margin = float(high) - value if errors and high else 0.0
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
    yield "fig15", model_name(model), panels, series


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
                    [[measure(index.get((m, op, key), {}), mode+"_", errors=True) for mode in MODES] for m in models]))
    if not panels:
        raise ValueError("No Save or HW1 Piggyback measurements")
    yield "fig16", "Concord  /  Piggyback", panels, MODES


def scale_points(rows, *, intervals=False):
    """Select E2E measurements only. Failed measurements break the line."""
    points = {}
    for row in rows:
        op, scheme = row["operation"], row["scheme"]
        if op not in SCALE_PANELS or scheme not in SCHEMES:
            raise ValueError(f"Unexpected Figure 12 operation or scheme: {op}, {scheme}")
        if row["metric"] != SCALE_PANELS[op][0]:
            continue
        key = op, scheme, int(row["nodes"])
        if key in points:
            raise ValueError(f"Duplicate Figure 12 measurement {key}")
        result = measure(row, errors=True)
        if isinstance(result, str):
            result = (math.nan, 0.)
        points[key] = result if intervals else result[0]
    if not points:
        raise ValueError("No Figure 12 saving or recovery metrics")
    return points


def line_panels(rows, kind):
    missing = (math.nan, 0.)
    if kind == "scale":
        points = scale_points(rows, intervals=True)
        sizes = tuple(sorted({n for _, _, n in points}))
        selected = {scheme for _, scheme, _ in points}
        series = {s: (*SCHEMES[s], marker) for s, marker in zip(SCHEMES, "os^vD") if s in selected}
        panels = [(title, sizes, [[points.get((op, s, n), missing) for n in sizes]
                                   for s in series]) for op, (_, title) in SCALE_PANELS.items()]
        return "fig12", panels, series

    points = {}
    for row in rows:
        key = int(row["coding_k"]), int(row["coding_m"])
        if key in points or key not in FIG13_LAYOUTS:
            raise ValueError(f"Duplicate or unexpected coding layout {key}")
        points[key] = {}
        for op in CODING_SERIES:
            if row.get(op+"_status") == "completed":
                points[key][op] = measure(row, op+"_", errors=True, field="s")
    panels = []
    for i, (var, title) in enumerate((("k", "(a) Fixed m = 2"), ("m", "(b) Fixed k = 2"))):
        layouts = [pair for pair in FIG13_LAYOUTS if pair[1-i] == 2]
        labels = [f"{var}={pair[i]}" for pair in layouts]
        panels.append((title, labels, [[points.get(pair, {}).get(op, missing) for pair in layouts]
                                       for op in CODING_SERIES]))
    return "fig13", panels, CODING_SERIES


def render(rows, kind, output):
    # Keep Matplotlib optional for training and CSV-only reports.
    from paper_plots import draw_bars, draw_lines

    first = rows[0]
    source = first["platform"]
    if first["simulation"].lower() == "true":
        source += " single-host simulation"
    if first["smoke"].lower() == "true":
        source += " · synthetic data"
    output.mkdir(parents=True, exist_ok=True)
    if kind in ("scale", "coding"):
        name, panels, series = line_panels(rows, kind)
        draw_lines(output, name, panels, series, source+" · GPT-14B")
    else:
        figures = main_panels(rows) if kind == "main" else parity_panels(rows)
        for name, note, panels, series in figures:
            tag = source + (" · GPT-" + note if name == "fig15" else "")
            draw_bars(output, name, panels, series, tag)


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
