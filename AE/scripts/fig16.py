"""Compare paired Concord parity modes without pooling their samples."""

from report import table


def comparison(directory, summaries, manifest):
    pairs = {}
    for row in summaries:
        key = row["model"], row["operation"], row["metric"]
        pair = pairs.setdefault(key, {})
        mode = row["async_parity"]
        if mode in pair:
            raise ValueError(f"Duplicate parity mode for {key}")
        pair[mode] = row

    rows = []
    for (model, op, metric), pair in pairs.items():
        meta = next(iter(pair.values()))
        result = {k: meta[k] for k in ("platform", "simulation", "smoke", "nodes", "nic_limit_gbps")}
        result.update(model=model, operation=op, metric=metric)
        for mode in ("off", "on"):
            row = pair.get(mode, {})
            result[mode+"_n"] = row.get("n", 0)
            result[mode+"_status"] = row.get("status", "missing")
            if result[mode+"_status"] == "completed":
                result[mode+"_mean_s"] = row["mean_s"]
        if result.get("off_mean_s", 0) > 0 and "on_mean_s" in result:
            result["reduction_pct"] = 100 * (1 - result["on_mean_s"] / result["off_mean_s"])
        rows.append(result)
    table(directory/"fig16.csv", rows, [
        "platform", "simulation", "smoke", "nodes", "nic_limit_gbps", "model", "operation", "metric",
        "off_mean_s", "on_mean_s", "reduction_pct", "off_n", "on_n", "off_status", "on_status"])
    lines = ["# Figure 16 · Concord async parity", "",
             f'{manifest["platform"]} · {manifest["status"]} · '
             + ("single-host simulation" if manifest.get("simulation") else "four servers")
             + (" · synthetic data" if manifest.get("smoke") else ""), "",
             "See `fig16.csv` for paired means, `summary.csv` for statistics and `samples.csv` for individual cycles.",
             "Reduction is (off − on) / off. Incomplete cases have no mean.", "",
             "Save uses the core checkpoint window. Its next iteration excludes the next checkpoint.",
             "HW1 ends at the last model H2D. The next iteration starts at first-layer forward on the recovering ranks.",
             "The two HW1 intervals overlap.", "",
             "| Model | Operation | Metric | Off (s) | On (s) | Reduction |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in rows:
        values = [f"{r[k]:.4f}" if k in r else "—" for k in ("off_mean_s", "on_mean_s")]
        delta = f'{r["reduction_pct"]:.1f}%' if "reduction_pct" in r else "—"
        lines.append("| " + " | ".join([r["model"], r["operation"], r["metric"], *values, delta]) + " |")
    (directory/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
