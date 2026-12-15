"""Offline aggregation of measured E2E and Piggyback cycles."""
import argparse
import csv
import math
import json
from pathlib import Path, PurePosixPath
import statistics

from common import read_json, repo_path, workload_id
from timing import EXPORT_METRICS, PROTOCOL, apply_training_mean, needs_training, replay_record, training_mean


def finished_layerwise_case(directory, case, manifest):
    """Recover a zero-exit job's complete events if finalization skipped its JSON."""
    if case["scheme"] != "concord" or case["operation"] not in ("hw1", "hw2") or case["status"] != "failed":
        return case
    count = manifest["config"]["sampling"]["measured_repeats"]
    world = manifest["config"]["parallelism"]["nodes"] * manifest["config"]["parallelism"]["gpus_per_node"]
    candidates = []
    for raw in (directory/"raw"/workload_id(case)).glob("measure-"+case["operation"]+"-*"):
        try:
            jobs = read_json(raw/"jobs.json")
            if set(jobs) != {str(i) for i in range(manifest["config"]["parallelism"]["nodes"])}: continue
            metadata = [json.loads(job["env"]["AE_JOB"]) for job in jobs.values()]
            if not metadata or any(m["case"]["id"] != case["id"] or m["phase"] != "measure"
                                   or m["expected_world"] != world for m in metadata): continue
            if any(read_json(raw/("node"+node)/"exit.json")["exit_code"] != 0 for node in jobs): continue
            limiter = manifest.get("cluster", {}).get("nic_limiter") or {}
            if limiter.get("enabled"):
                stats = [read_json(path) for path in raw.glob("node*/nic-limit-rank-*.json")]
                if len(stats) != world or {s["rank"] for s in stats} != set(range(world)): continue
                if any(s["unknown_peers"] or s["limited_bytes"] < 0
                       or not math.isclose(s["gbps"], limiter["gbps"]) for s in stats): continue
                if not sum(s["limited_bytes"] for s in stats): continue
            failed = metadata[0]["failed_ranks"]
            if any(m["failed_ranks"] != failed for m in metadata): continue
            records = []
            for path in raw.glob("node*/events-rank-*.jsonl"):
                events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                rank = int(path.stem.removeprefix("events-rank-"))
                if any(e["rank"] != rank for e in events): raise ValueError("Event rank mismatch")
                samples = [e for e in events if e["event"] == "recovery_sample"]
                if rank in failed:
                    milestones = {e["sample"]:e["values"] for e in events
                                  if e["event"] == "native_recovery_summary" and e["name"] == "concord_model_h2d"}
                    for sample in samples:
                        value = milestones[sample["repeat"]]
                        if (not value["model_h2d_timed_layers"]
                            or value["model_h2d_timed_layers"] != value["model_h2d_total_layers"]
                            or not math.isclose(value["model_h2d_done_s"], sample["metrics"]["recovery_s"], abs_tol=1e-6)):
                            raise ValueError("Incomplete/mismatched last-layer milestone")
                record = dict(schema=2, rank=rank, world=world, phase="measure", status="completed",
                              case=case["id"], affected=rank in failed, samples=samples)
                records.append(replay_record(case, record, events))
            from controller import aggregate_cycles
            values = aggregate_cycles(records, world, case, count)
            candidates.append(dict(case, status="completed", repeats=[dict(repeat=i, attempt=raw.name,
                status="completed", directory=str(raw), timing_protocol=PROTOCOL, metrics=value,
                checks="complete-rank-event-replay; process-exit=0; native-last-layer-milestone")
                for i,value in enumerate(values,1)]))
        except (ValueError, KeyError, OSError):
            continue  # Missing, nonzero-exit or partial jobs remain failures.
    if len(candidates) > 1: raise ValueError("Ambiguous successful event replay: " + case["id"])
    return candidates[0] if candidates else case


def core_repeats(directory, case, manifest):
    """Use rank-local windows before rank maxima; never subtract rank maxima."""
    repeats, cache = [], {}
    world = manifest["config"]["parallelism"]["nodes"] * manifest["config"]["parallelism"]["gpus_per_node"]
    for repeat in case["repeats"]:
        if repeat["status"] != "completed":
            repeats.append(repeat); continue
        if repeat.get("timing_protocol") == PROTOCOL:
            repeats.append(dict(repeat, metrics={k:v for k,v in repeat["metrics"].items() if k in EXPORT_METRICS})); continue
        original = PurePosixPath(repeat.get("directory", ""))
        raw = directory / "raw" / Path(*original.parts[-2:])
        if not raw.is_dir():
            raise ValueError("Missing raw native timing events; refusing legacy outer-window CSV: " + case["id"])
        if raw not in cache:
            records = []
            for path in raw.glob("node*/result-rank-*.json"):
                record = read_json(path)
                events_path = path.with_name("events-rank-" + f"{record['rank']:04d}" + ".jsonl")
                events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
                records.append(replay_record(case, record, events))
            from controller import aggregate_cycles
            cache[raw] = aggregate_cycles(records, world, case, manifest["config"]["sampling"]["measured_repeats"])
        repeats.append(dict(repeat, metrics=cache[raw][repeat["repeat"]-1], timing_protocol=PROTOCOL))
    for repeat in repeats:
        if repeat["status"] == "completed":
            repeat["metrics"] = apply_training_mean(case, repeat["metrics"], manifest)
    return repeats

# Two-sided 95% Student-t critical values for df=1..30.
T95 = [None, 12.7062047364, 4.3026527297, 3.1824463053, 2.7764451052,
       2.5705818356, 2.4469118511, 2.3646242516, 2.3060041352,
       2.2621571629, 2.2281388520, 2.2009851601, 2.1788128297,
       2.1603686565, 2.1447866879, 2.1314495456, 2.1199052992,
       2.1098155778, 2.1009220402, 2.0930240544, 2.0859634473,
       2.0796138447, 2.0738730679, 2.0686576104, 2.0638985616,
       2.0595385528, 2.0555294386, 2.0518305165, 2.0484071418,
       2.0452296421, 2.0422724563]
PRIMARY = {"save": ["save_ready_s", "iteration_with_save_s"],
           "sw": ["recovery_s"], "hw1": ["recovery_s"],
           "hw2": ["recovery_s", "wasted_time_s"]}


def stats(values):
    if not 2 <= len(values) <= 31 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Expected 2..31 finite nonnegative cycle samples")
    mean, std = statistics.mean(values), statistics.stdev(values)
    margin = T95[len(values)-1] * std / math.sqrt(len(values))
    return dict(mean_s=mean, std_s=std, ci95_low_s=mean-margin, ci95_high_s=mean+margin, n=len(values))


def table(path, rows, fields):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def report_coding(directory, summaries, plots):
    layouts = {}
    columns = ["platform", "nodes", "model", "smoke", "simulation", "coding_k", "coding_m"]
    for row in summaries:
        key = row["coding_k"], row["coding_m"]
        point = layouts.setdefault(key, {k: row[k] for k in columns})
        op = row["operation"]
        if op+"_status" in point:
            raise ValueError(f"Duplicate Figure 13 observation for {key} {op}")
        point[op+"_status"] = row["status"]
        if row["status"] == "completed":
            point[op+"_s"] = row["mean_s"]
    fields = columns + ["save_s", "sw_s", "hw1_s", "save_status", "sw_status", "hw1_status"]
    table(directory/"fig13.csv", layouts.values(), fields)
    (directory/"README.md").write_text(
        "# Figure 13 · Concord coding parameters\n\n"
        "Each row of `fig13.csv` gives mean times in seconds for one (k, m) layout on eight L20 nodes. "
        "Incomplete measurements are blank. Both panels share (2, 2). "
        "See `summary.csv` for sample counts and confidence intervals and `samples.csv` for individual cycles.\n",
        encoding="utf-8")
    if plots:
        from plot import render_run
        render_run(directory, "coding")


def report(directory, plots=False):
    directory = repo_path(directory)
    manifest = read_json(directory/"manifest.json")
    if manifest.get("kind") == "scalability":
        summaries = report_scalability(directory, manifest)
        if plots:
            from plot import render_run
            render_run(directory, "scale")
        return summaries
    samples, summaries = [], []
    platform_name = manifest.get("platform", "L20")
    simulation = bool(manifest.get("simulation", False))
    required = manifest["config"]["sampling"]["measured_repeats"]
    cases = [finished_layerwise_case(directory, c, manifest) for c in manifest["cases"]]
    cases = [dict(c, repeats=core_repeats(directory, c, manifest)) for c in cases]
    fig16 = bool(cases) and all(c["figure"] == "fig16" for c in cases)
    fig13 = bool(cases) and all(c["figure"] == "fig13" for c in cases)
    for c in cases:
        done = [r for r in c["repeats"] if r["status"] == "completed"]
        if len({r["repeat"] for r in done}) != len(done):
            raise ValueError("Duplicate successful repetition: " + c["id"])
        if any(r["repeat"] not in range(1, required+1) for r in done):
            raise ValueError("Repetition index outside configured range")
        base = {k: c[k] for k in ("id", "experiment", "figure", "model", "scheme", "operation")}
        base.update(platform=platform_name, smoke=manifest.get("smoke", False),
                    nic_limit_gbps=(manifest.get("cluster", {}).get("nic_limiter") or {}).get("gbps", ""),
                    simulation=simulation, physical_nodes=manifest.get("physical_nodes",manifest["config"]["parallelism"]["nodes"]))
        base.update({k: c.get(k, "") for k in ("nodes", "coding_k", "coding_m", "coding_group_nodes", "replicas", "storage_multiplier", "failed_node_count")})
        base["failed_node_ids"] = ";".join(map(str, c.get("failed_node_ids", [])))
        metrics = sorted(set(PRIMARY[c["operation"]]) | {k for r in done for k in r["metrics"]})
        if fig13:
            metrics = ["save_ready_s" if c["operation"] == "save" else "recovery_s"]
        if fig16:
            base["async_parity"] = c["async_parity"]
            metrics = ["save_ready_s" if c["operation"] == "save" else "recovery_s", "next_iteration_s"]
        for r in c["repeats"]:
            if r["status"] != "completed":
                samples.append(dict(base, repeat=r["repeat"], attempt=r["attempt"], status=r["status"], error=r.get("error", "")))
            else:
                for metric, value in r["metrics"].items():
                    if metric not in EXPORT_METRICS or ((fig13 or fig16) and metric not in metrics): continue
                    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        raise ValueError("Invalid completed measurement")
                    samples.append(dict(base, repeat=r["repeat"], attempt=r["attempt"], metric=metric, seconds=value,
                                        status="completed", checks=r.get("checks", "native-training")))
        for metric in metrics:
            values = [r["metrics"][metric] for r in done if metric in r["metrics"]]
            valid = c["status"] == "completed" and len(done) == required and len(values) == required
            row = dict(base, metric=metric, status=c["status"] if not valid else "completed", n=len(values))
            if c["status"] == "completed" and not valid: row["status"] = "incomplete"
            if valid: row.update(stats(values))
            summaries.append(row)
    base_fields = ["id", "experiment", "figure", "platform", "smoke", "simulation", "physical_nodes", "nic_limit_gbps", "model", "scheme", "operation",
                   "nodes", "coding_k", "coding_m", "coding_group_nodes", "replicas", "storage_multiplier", "failed_node_count", "failed_node_ids"]
    if fig16:
        base_fields.append("async_parity")
    table(directory/"samples.csv", samples, base_fields+["repeat", "attempt", "metric", "seconds", "status", "checks", "error"])
    table(directory/"summary.csv", summaries, base_fields+["metric", "mean_s", "std_s", "ci95_low_s", "ci95_high_s", "n", "status"])
    if fig13:
        report_coding(directory, summaries, plots)
        return summaries
    platform_text = "Platform: **"+platform_name+"**. "
    platform_text += ("Single-host simulation with four logical nodes; shared CPU/PCIe/NIC resources." if simulation
                      else "These are new measurements, not the original paper numbers.")
    if fig16:
        from fig16 import comparison
        comparison(directory, summaries, manifest)
        if plots:
            from plot import render_run
            render_run(directory, "piggyback")
        return summaries
    training_note = ""
    if "training_baselines" in manifest:
        rows = []
        for model, baseline in manifest["training_baselines"].items():
            if baseline["status"] != "completed": continue
            mean = training_mean(baseline, required)
            rows.extend(dict(model=model, repeat=i, training_s=t, mean_s=mean)
                        for i,t in enumerate(baseline["samples_s"], 1))
        table(directory/"training_baseline.csv", rows, ["model", "repeat", "training_s", "mean_s"])
        training_note = ("See `training_baseline.csv` for standalone training. T is the mean of the per-step "
                         "rank maxima for each model. Fig.9 uses T + save_ready_s and Fig.11 uses T + recovery_s. "
                         "Confidence intervals hold T fixed.")
    elif any(needs_training(c) for c in cases):
        training_note = ("Legacy run without standalone training. Iteration and wasted time use the training "
                         "steps observed in the save and recovery jobs.")
    text = ["# Concord E2E results", "", platform_text, "",
            "Run status: " + manifest.get("status", "unknown"), "",
            "Read `summary.csv` for statistics and `samples.csv` for each repetition. Raw rank events and logs are in `raw/`.", "",
            "Only complete cases with all configured cycles receive statistics. Samples are consecutive cycles in one job, not independent process launches.", "",
            training_note, "",
            "Timing protocol: core-pipeline-v1. Saving uses the native D2H/network/coding pipeline window after workspace allocation/registration and before checkpoint file writes. Measured cycles do not write payload files.",
            "Bulk recovery uses native network/decode/rebuild time followed by state injection/H2D; file reads, workspace allocation, connection initialization and setup barriers are excluded. Concord HW retains its existing last-model-H2D CUDA milestone and pipeline overlap. Background parity is excluded.",
            "Fig.15(a)/(b) reuse native save and HW1 stage timings from these same jobs; see breakdown.csv. Overlapping stage durations must not be added to derive E2E.",
            "Setup diagnostics remain only in raw logs and are not exported to CSV.", "",
            "There is no separate recovery-validation job, GPU-state poisoning, or byte hashing. The observer adds no CUDA waits or distributed barriers to save or recovery.", "",
            "A zero-exit Concord HW job with complete rank events and verified last-layer milestones can be reconstructed when final result JSON files are absent. Original controller failures and raw logs remain unchanged.", "",
            "No real VM/process destruction or communicator restart is performed.", "",
            "| Case | Status | Successful repeats |", "| --- | --- | --- |"]
    for c in cases:
        text.append(f"| {c['id']} | {c['status']} | {sum(r['status']=='completed' for r in c['repeats'])}/{required} |")
    (directory/"README.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    breakdowns = []
    for c in cases:
        if c["operation"] not in ("save", "hw1"): continue
        mapping = ({"E2E_s": "save_ready_s", "D2H_s": "save_d2h_s", "Net_s": "save_net_s", "Enc_s": "save_encode_s"}
                   if c["operation"] == "save" else
                   {"E2E_s": "recovery_s", "H2D_s": "recovery_h2d_s", "Net_s": "recovery_net_s", "Dec_s": "recovery_decode_s"})
        for r in c["repeats"]:
            if r["status"] != "completed": continue
            row = dict(id=c["id"], model=c["model"], scheme=c["scheme"], nodes=c.get("nodes", ""), repeat=r["repeat"],
                       panel="fig15a" if c["operation"] == "save" else "fig15b", operation=c["operation"])
            row.update({label: r["metrics"].get(key, "") for label, key in mapping.items()})
            row["status"] = "completed" if all(v != "" for v in [row[k] for k in mapping]) else "missing-native-stage-timing"
            breakdowns.append(row)
    table(directory/"breakdown.csv", breakdowns, ["id", "panel", "model", "scheme", "nodes", "operation", "repeat", "E2E_s", "D2H_s", "H2D_s", "Net_s", "Enc_s", "Dec_s", "status"])
    if plots:
        from plot import render_run
        render_run(directory, "main")
    return summaries


def report_scalability(directory, manifest):
    """Concatenate node-scale tables; never pool repetitions across node counts."""
    all_samples, all_summaries, all_breakdowns = [], [], []
    lines = ["# L20 node scalability results", "", "Each node count uses the same fixed model configuration.", "",
             "Statistics are computed separately for each scale. Missing/failed cases are not zero measurements.", "",
             "| Nodes | Child run | Status |", "| --- | --- | --- |"]
    for child in manifest["children"]:
        path = repo_path(child["run_dir"])
        state = child["status"]
        if (path/"manifest.json").is_file():
            report(path, plots=False)
            state = read_json(path/"manifest.json").get("status", state)
            for name, target in (("samples.csv", all_samples), ("summary.csv", all_summaries), ("breakdown.csv", all_breakdowns)):
                with (path/name).open(newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        row["nodes"] = child["nodes"]
                        row["child_run"] = child["run_id"]
                        target.append(row)
        lines.append(f"| {child['nodes']} | {child['run_id']} | {state} |")
    for name, values in (("samples.csv", all_samples), ("summary.csv", all_summaries), ("breakdown.csv", all_breakdowns)):
        fields = list(dict.fromkeys(["nodes", "child_run"] + [k for row in values for k in row]))
        table(directory/name, values, fields)
    (directory/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return all_summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--plots", action="store_true", help="Optional later use; default generates only CSV and navigation")
    p.add_argument("--no-plots", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    report(a.run_dir, plots=a.plots and not a.no_plots)
