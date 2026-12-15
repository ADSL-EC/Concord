"""Observe native checkpoint timers and time a separate training-only run."""
import functools
import json
import os
from pathlib import Path
import runpy
import sys
import time
from timing import PROTOCOL, bulk_recovery_metrics, save_metrics

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def replace_references(old, new):
    for name, module in list(sys.modules.items()):
        if name.startswith("megatron.") and module is not None:
            for key, value in list(vars(module).items()):
                if value is old: setattr(module, key, new)


def flush_nic_limiter_stats():
    """Persist external counters before Concord bypasses atexit via os._exit."""
    if not os.environ.get("NIC_PARTITION_SESSION"): return False
    import ctypes
    flush = getattr(ctypes.CDLL(None), "nic_partition_flush_stats", None)
    if flush is None: return False  # Older libraries remain subject to controller validation.
    flush.argtypes, flush.restype = [], ctypes.c_int
    if flush() != 0: raise RuntimeError("NIC limiter statistics flush failed")
    path = Path(os.environ["NIC_PARTITION_STATS_DIR"]) / ("nic-limit-rank-" + os.environ["RANK"] + ".json")
    if not path.is_file(): raise RuntimeError("NIC limiter statistics missing after explicit flush")
    return True


class Observer:
    def __init__(self, job):
        self.job = job
        self.rank = int(os.environ["RANK"])
        self.path = Path(job["output"]); self.path.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self.metrics = {}
        self.sources = {}
        self.recovery_started = False
        self.recovery_pending = False
        self.core_start = None
        self.sample_index = 0
        self.last_step = None
        self.save_iteration = None
        self.save_stages = {}

    @property
    def affected(self):
        return self.rank in self.job["failed_ranks"]

    @property
    def layerwise(self):
        return self.job["case"]["scheme"] == "concord" and self.job["case"]["operation"] in ("hw1", "hw2")

    @property
    def fig16(self):
        return self.job["case"].get("figure") == "fig16"

    def record_next_save_step(self, iteration, elapsed, skipped):
        # The last measured save is followed by the training step of the
        # persistence iteration. Its file write happens after train_step.
        index = iteration - self.job["first_measured_iteration"]
        if not 1 <= index <= self.job["measured_repeats"]:
            return
        if skipped or len(self.samples) != index or self.samples[-1]["iteration"] != iteration-1:
            raise RuntimeError("Missing or misaligned training step after Figure 16 save")
        sample = self.samples[-1]
        sample["metrics"]["next_iteration_s"] = elapsed
        sample["sources"]["next_iteration_s"] = "following train_step, excluding checkpoint"
        self.emit("save_sample", **sample)

    def record_recovery_step(self, start, end):
        self.metrics["recovery_cycle_s"] = end - self.core_start
        if not self.fig16:
            self.metrics["next_iteration_s"] = end - start
        elif self.affected:
            # Both intervals share this rank's native recovery timer origin.
            # First-layer forward overlaps recovery of later layers.
            first = self.metrics.get("recovery_to_first_layer_s")
            if first is None or not 0 <= first <= self.metrics["recovery_cycle_s"]:
                raise RuntimeError("Missing or invalid Figure 16 first-layer forward marker")
            self.metrics["next_iteration_s"] = self.metrics["recovery_cycle_s"] - first
            self.sources["next_iteration_s"] = "first-layer forward start to train_step end"

    def emit(self, event, **fields):
        with (self.path / f"events-rank-{self.rank:04d}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event=event, monotonic_ns=time.monotonic_ns(), rank=self.rank, **fields), allow_nan=False) + "\n")

    def hook(self, module, name, factory):
        old = getattr(module, name)
        new = functools.wraps(old)(factory(old))
        setattr(module, name, new)
        replace_references(old, new)

    def record_summary(self, name, values):
        """Consume the same values already emitted by the native logging hooks."""
        if not self.recovery_started: return
        if name == "concord_model_h2d" and self.layerwise and self.affected:
            count = int(values.get("model_h2d_timed_layers", 0))
            total = int(values.get("model_h2d_total_layers", 0))
            if not count or count != total:
                raise RuntimeError("Incomplete native last-layer H2D timing coverage")
            self.metrics["recovery_s"] = float(values["model_h2d_done_s"])
            self.metrics["recovery_model_h2d_span_s"] = float(values["model_h2d_span_s"])
            self.metrics["recovery_h2d_s"] = float(values["model_h2d_span_s"])
            self.sources["recovery_s"] = "concord_model_h2d.model_h2d_done_s"
        elif name == "concord_hw_pipeline":
            for source, target in (("recovery_net_s", "recovery_net_s"), ("recovery_decode_s", "recovery_decode_s")):
                if source in values: self.metrics[target] = float(values[source])
        elif name == "recovery_first_layer_start" and self.affected and values.get("present", False):
            self.metrics["recovery_to_first_layer_s"] = float(values["elapsed_s"])
        self.emit("native_recovery_summary", sample=self.sample_index, name=name, values=values)

    def training_step(self, old, get_args, synchronize):
        def call(*a, **kw):
            iteration = int(get_args().curr_iteration) + 1
            repeat = iteration - self.job["first_measured_iteration"] + 1
            if not 1 <= repeat <= self.job["measured_repeats"]:
                return old(*a, **kw)
            synchronize()
            start = time.perf_counter()
            result = old(*a, **kw)
            synchronize()
            elapsed = time.perf_counter() - start
            if result[1]:
                raise RuntimeError("Training-only optimizer iteration was skipped")
            sample = dict(repeat=repeat, metrics=dict(training_s=elapsed),
                          sources=dict(training_s="train_step with CUDA completion"))
            self.samples.append(sample)
            self.emit("training_sample", iteration=iteration, **sample)
            return result
        return call

    def install(self):
        import megatron.training.training as tr
        from megatron.training import get_args
        if self.job["phase"] == "train":
            import torch
            self.hook(tr, "train_step", lambda old: self.training_step(old, get_args, torch.cuda.synchronize))
            return
        import megatron.training.checkpointing as cp
        import megatron.training.global_vars as gv
        from megatron.core.timers import Timer
        modules = [__import__("megatron.training."+name+"_legacy", fromlist=["*"])
                   for name in ("concord", "gemini_replicas", "basic_ec", "eccheck")]

        def core(old):
            def call(*a, **kw):
                result = old(*a, **kw)
                if self.recovery_started:
                    self.core_start = gv.get_recovery_to_forward_timer_start()
                return result
            return call
        self.hook(gv, "start_recovery_to_forward_timer", core)
        self.hook(gv, "restart_recovery_to_forward_timer", core)

        def mark(old):
            def call(label):
                result = old(label)
                if self.recovery_started and label == "h2d_done" and self.affected and not self.layerwise:
                    timer = gv._GLOBAL_RECOVERY_TO_FORWARD_TIMER
                    if timer is None: raise RuntimeError("Missing native recovery timer")
                    self.metrics["recovery_s"] = float(timer["marks"][-1][1] - timer["start"])
                    self.sources["recovery_s"] = "recovery_to_forward.h2d_done"
                return result
            return call
        self.hook(gv, "mark_recovery_to_forward_timer", mark)

        def summary(old):
            def call(name, values):
                result = old(name, values)
                self.record_summary(name, values)
                return result
            return call
        self.hook(gv, "stash_recovery_timing_summary", summary)

        def restored(old):
            def call(h2d_s):
                if self.recovery_started:
                    values = (gv.get_ft_load_timing_context() or {}).get("timings", {})
                    self.metrics["restore_h2d_s"] = float(h2d_s)
                    if not self.layerwise: self.metrics["recovery_h2d_s"] = float(h2d_s)
                    if not self.layerwise:
                        self.metrics.update(bulk_recovery_metrics(values, h2d_s,
                            replication=self.job["case"]["scheme"].startswith("gemini")))
                        self.sources["recovery_s"] = "native network/decode/rebuild + state injection; setup excluded"
                    for source, target in (("network_encode", "transfer_decode_s"), ("net_s", "recovery_net_s"),
                                           ("decode_s", "recovery_decode_s")):
                        if source in values: self.metrics[target] = float(values[source])
                    # Replication has no decoding stage.
                    if self.job["case"]["scheme"].startswith("gemini"):
                        self.metrics["recovery_decode_s"] = 0.0
                    self.emit("restore_subwindows", sample=self.sample_index, h2d_s=float(h2d_s), native_timings=values)
                return old(h2d_s)
            return call
        self.hook(cp, "_stash_inprocess_ft_load_timing", restored)

        def recover(old):
            def call(models, optimizer, scheduler, *a, **kw):
                args = get_args()
                if not getattr(args, "ft_inprocess_recovery_benchmark", False): return old(models, optimizer, scheduler, *a, **kw)
                if sorted(cp._inprocess_recovery_failed_ranks(args) or []) != self.job["failed_ranks"]:
                    raise RuntimeError("Native failed-rank layout differs from AE configuration")
                self.metrics, self.sources = {}, {}
                self.core_start = None
                self.sample_index = len(self.samples)+1
                self.recovery_started = True
                result = old(models, optimizer, scheduler, *a, **kw)
                if not result: raise RuntimeError("Expected an in-process recovery cycle")
                self.recovery_pending = True
                return result
            return call
        self.hook(cp, "run_inprocess_ft_recovery_benchmark", recover)

        def step(old):
            def call(*a, **kw):
                start = time.time()
                result = old(*a, **kw)
                end = time.time()
                self.last_step = dict(start=start, seconds=end-start, iteration=int(get_args().curr_iteration)+1)
                if self.fig16 and self.job["phase"] == "save":
                    self.record_next_save_step(self.last_step["iteration"], end-start, bool(result[1]))
                if self.recovery_pending:
                    if bool(result[1]): raise RuntimeError("Recovered optimizer iteration was skipped")
                    if not self.core_start: raise RuntimeError("Missing native recovery start")
                    if self.affected and "recovery_s" not in self.metrics:
                        raise RuntimeError("Missing native full-recovery completion point")
                    self.record_recovery_step(start, end)
                    self.samples.append(dict(repeat=self.sample_index, metrics=dict(self.metrics), sources=dict(self.sources)))
                    self.emit("recovery_sample", **self.samples[-1])
                    if self.layerwise and len(self.samples) == self.job["measured_repeats"]:
                        # The native exit-after-forward path may call os._exit
                        # before runpy returns. Persist completed steps now;
                        # node.execute still requires a successful process exit.
                        self.write_result()
                    self.recovery_pending = self.recovery_started = False
                elif (self.job["phase"] == "save" and bool(result[1])
                      and self.job["first_measured_iteration"] <= self.last_step["iteration"]
                      < self.job["first_measured_iteration"]+self.job["measured_repeats"]):
                    raise RuntimeError("Optimizer iteration was skipped")
                return result
            return call
        self.hook(tr, "train_step", step)

        def before_force_exit(old):
            def call(*a, **kw):
                if flush_nic_limiter_stats(): self.emit("nic_limiter_stats_flushed")
                return old(*a, **kw)
            return call
        self.hook(tr, "_force_exit_after_concord_load", before_force_exit)

        def save(old):
            def call(iteration, *a, **kw):
                self.save_iteration, self.save_stages = iteration, {}
                try: return old(iteration, *a, **kw)
                finally: self.save_iteration = None
            return call
        self.hook(tr, "save_checkpoint_and_time", save)

        def stop(old):
            def call(timer, *a, **kw):
                before = timer._elapsed
                result = old(timer, *a, **kw)
                if timer.name == "save-checkpoint" and self.save_iteration is not None and self.job["phase"] == "save":
                    index = self.save_iteration-self.job["first_measured_iteration"]+1
                    if 1 <= index <= self.job["measured_repeats"]:
                        if self.last_step is None or self.last_step["iteration"] != self.save_iteration:
                            raise RuntimeError("Unaligned train/save measurement")
                        # Exact native Timer.stop endpoint: no extra synchronize,
                        # barrier, or parity drain introduced by the observer.
                        elapsed = timer._elapsed-before
                        end = timer._start_time+elapsed
                        metrics = dict(self.save_stages, save_ready_s=elapsed,
                                       iteration_with_save_s=end-self.last_step["start"])
                        metrics = save_metrics(metrics)
                        sample = dict(repeat=index, iteration=self.save_iteration, metrics=metrics,
                                      sources=dict(save_ready_s="native core pipeline e2e_s", iteration_with_save_s="train_step + core save; outer save setup excluded"))
                        self.samples.append(sample)
                        if not self.fig16:
                            self.emit("save_sample", **sample)
                return result
            return call
        self.hook(Timer, "stop", stop)

        def stage_timings(old):
            def call(values):
                result = old(values)
                if self.save_iteration is not None and "e2e_s" in values and "d2h_s" in values:
                    self.save_stages.update({"save_"+k: float(v) for k, v in result.items()
                                             if k.endswith("_s") and isinstance(v, (float, int))})
                    if "native_net_s" in result and "net_s" not in result:
                        self.save_stages["save_net_s"] = float(result["native_net_s"])
                    if self.job["case"]["scheme"].startswith("gemini"):
                        self.save_stages["save_encode_s"] = 0.0
                    self.emit("native_save_stages", iteration=self.save_iteration, values=result)
                return result
            return call
        for module in modules: self.hook(module, "_timing_max_dict", stage_timings)

    def finish(self, error=None):
        if error is None and self.job["case"]["scheme"] == "concord":
            from megatron.training import concord_legacy as c
            c.wait_for_concord_parity_flush()
            c._wait_previous_async_writers()
            if self.job["phase"] == "measure": c.concord_wait_for_async_recovery()
        if error is None and self.job["phase"] in ("save", "prepare"):
            if not (Path(self.job["checkpoint"])/"latest_checkpointed_iteration.txt").is_file():
                raise RuntimeError("Save did not produce a reusable checkpoint tracker")
        if error is None and self.job["phase"] != "prepare":
            if [s["repeat"] for s in self.samples] != list(range(1, self.job["measured_repeats"]+1)):
                raise RuntimeError("Incomplete measured cycles")
        self.write_result(error)

    def write_result(self, error=None):
        record = dict(schema=2, timing_protocol=PROTOCOL, rank=self.rank, world=self.job["expected_world"], case=self.job["case"]["id"],
                      phase=self.job["phase"], status="failed" if error else "completed", error=str(error) if error else None,
                      samples=self.samples, affected=self.affected, smoke=self.job["smoke"])
        (self.path/f"result-rank-{self.rank:04d}.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")


def main():
    os.chdir(ROOT)
    job = json.loads(os.environ["AE_JOB"])
    local_rank = int(os.environ["LOCAL_RANK"])
    cpus = job["cpu_sets"][local_rank]
    os.sched_setaffinity(0, cpus)
    if set(os.sched_getaffinity(0)) != set(cpus):
        raise RuntimeError("Rank CPU affinity differs from the requested allocation")
    # An A800 rank may also use the 16 SMT siblings for communication.
    # Native coding pools always take exactly 16 CPU IDs, one per core.
    coding_cpus = cpus[:16]
    if len(cpus) == 32:
        for primary, sibling in zip(coding_cpus, cpus[16:]):
            path = Path(f"/sys/devices/system/cpu/cpu{primary}/topology/thread_siblings")
            if int(path.read_text().replace(",", ""), 16) != (1 << primary) | (1 << sibling):
                raise RuntimeError(f"Expected an SMT pair for CPUs {primary} and {sibling}")
        print("AE_CPU_AFFINITY", json.dumps(dict(rank=int(os.environ["RANK"]),
              cpus=sorted(os.sched_getaffinity(0)), coding_cpus=coding_cpus)), flush=True)
    for key in ("CONCORD_RS_CPU_LIST", "BASIC_EC_RS_CPU_LIST", "ECCHECK_ENCODE_CPU_LIST", "ECCHECK_XOR_CPU_LIST"):
        os.environ[key] = ",".join(map(str, coding_cpus))
    import torch
    torch.cuda.set_device(local_rank)
    observer = Observer(job)
    try:
        observer.install()
        runpy.run_path(str(ROOT/"pretrain_gpt.py"), run_name="__main__")
    except BaseException as exc:
        observer.finish(exc)
        raise
    else:
        try: observer.finish()
        except BaseException as exc:
            observer.finish(exc)
            raise


if __name__ == "__main__":
    main()
