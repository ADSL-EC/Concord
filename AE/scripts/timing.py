"""Core checkpoint windows shared by live observation and offline CSV replay."""
import math
import statistics

PROTOCOL = "core-pipeline-v1"
EXPORT_METRICS = {
    "save_ready_s", "iteration_with_save_s", "save_d2h_s", "save_net_s", "save_encode_s",
    "recovery_s", "recovery_h2d_s", "recovery_net_s", "recovery_decode_s",
    "next_iteration_s", "wasted_time_s",
}


def seconds(value):
    if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid core-stage timing")
    return float(value)


def needs_training(case):
    return not case.get("unsupported") and (case.get("figure"), case["operation"]) in (
        ("fig09", "save"), ("fig11", "hw2"))


def training_mean(baseline, count):
    samples = baseline.get("samples_s", [])
    if baseline.get("status") != "completed" or len(samples) != count or not samples:
        raise ValueError("Incomplete standalone training baseline")
    if any(seconds(t) <= 0 for t in samples):
        raise ValueError("Invalid standalone training duration")
    return statistics.mean(samples)


def apply_training_mean(case, metrics, manifest):
    # Old runs retain their observed timings. Never mix those into a new run.
    if not needs_training(case):
        return metrics
    if "training_baselines" not in manifest:
        if case["operation"] == "hw2" and "wasted_time_s" not in metrics:
            return dict(metrics, wasted_time_s=metrics["recovery_s"] + metrics["next_iteration_s"])
        return metrics
    baseline = manifest["training_baselines"].get(case["model"], {})
    mean = training_mean(baseline, manifest["config"]["sampling"]["measured_repeats"])
    if case["operation"] == "save":
        return dict(metrics, iteration_with_save_s=mean + seconds(metrics["save_ready_s"]))
    return dict(metrics, wasted_time_s=mean + seconds(metrics["recovery_s"]))


def save_metrics(values):
    result = dict(values)
    # Native e2e starts after checkpoint-buffer allocation/registration and the
    # setup barrier, and ends before file serialization/writes. D2H, network,
    # and coding overlap inside this window: never sum their busy times.
    core = seconds(values["save_e2e_s"])
    outer = seconds(values["save_ready_s"])
    iteration = seconds(values["iteration_with_save_s"])
    if core > outer + .001 or outer > iteration + .001:
        raise ValueError("Core save window exceeds enclosing timer")
    result.update(save_ready_s=core, iteration_with_save_s=iteration-outer+core)
    return result


def bulk_recovery_metrics(native, h2d, replication=False):
    # Bulk recovery completes network/decode/rebuild before state injection.
    # Native network_encode already measures their pipeline overlap. Its
    # prep_copy, allocation, connection setup and setup barrier are excluded.
    network = seconds(native["network_encode"])
    rebuild = seconds(native["rebuild_sd"])
    h2d = seconds(h2d)
    result = dict(recovery_s=network+rebuild+h2d, recovery_h2d_s=h2d)
    if "net_s" in native: result["recovery_net_s"] = seconds(native["net_s"])
    if "decode_s" in native: result["recovery_decode_s"] = seconds(native["decode_s"])
    if replication:
        # Gemini has no coding stage: its native transfer window is Net.
        result.update(recovery_net_s=network, recovery_decode_s=0.)
    return result


def replay_record(case, record, events):
    """Recompute an older observer's samples using its existing native events."""
    if record.get("timing_protocol") == PROTOCOL:
        return record
    restored = {}
    for event in events:
        if event["event"] == "restore_subwindows":
            index = event["sample"]
            if index in restored: raise ValueError("Duplicate native restore window")
            restored[index] = event
    samples = []
    for sample in record["samples"]:
        values = dict(sample["metrics"])
        if case["operation"] == "save":
            values = save_metrics(values)
        elif not (case["scheme"] == "concord" and case["operation"] in ("hw1", "hw2")):
            event = restored.get(sample["repeat"])
            if event is None:
                if record["affected"]: raise ValueError("Missing native restore window on affected rank")
                values = {k: v for k, v in values.items() if not k.startswith("recovery_")}
            else:
                values.update(bulk_recovery_metrics(event["native_timings"], event["h2d_s"],
                                                    replication=case["scheme"].startswith("gemini")))
        # Concord HW keeps its existing last-model-H2D CUDA milestone; summing
        # transfer/decode/H2D durations would destroy the pipeline overlap.
        samples.append(dict(sample, metrics={k: v for k, v in values.items() if k in EXPORT_METRICS}))
    return dict(record, samples=samples, timing_protocol=PROTOCOL)
