"""Offline Figure 16 checks. No SSH, GPUs, or training required."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common
import controller
import e2e
from entry import Observer
import report


def resolve(platform, *extra):
    args = e2e.parse_args(["--fig16", "--platform", platform, "--dry-run", *extra])
    cluster, config = e2e.resolve(args)
    return args, cluster, config


class Fig16Tests(unittest.TestCase):
    def test_matrix_and_parity_flags(self):
        for platform, models in [("a800", ["2p7b"]), ("l20", ["10b", "14b", "20b"])]:
            args, cluster, config = resolve(platform)
            self.assertEqual(args.run_id, platform+"-fig16")
            cases = common.cases(config)
            self.assertEqual(len(cases), len(models)*4)
            groups = common.workload_groups(cases)
            self.assertEqual(len(groups), len(models)*2)
            self.assertEqual([g["model"] for g in groups], [m for m in models for _ in range(2)])
            for group in groups:
                self.assertEqual([c["operation"] for c in group["cases"]], ["save", "hw1"])
                self.assertEqual(len({c["async_parity"] for c in group["cases"]}), 1)
            for c in cases:
                self.assertEqual(c["scheme"], "concord")
                save = c["operation"] == "save"
                job = common.job(cluster, config, c, cluster["nodes"][0], "/repo", "test", 1,
                                 "save" if save else "measure", 10430)
                argv = job["argv"]
                enabled = c["async_parity"] == "on"
                self.assertEqual("--concord-async-parity" in argv, save and enabled)
                self.assertEqual("--concord-recovery-async-parity" in argv, not save and enabled)
                self.assertEqual("--concord-async-recovery-forward" in argv, not save)
                self.assertEqual(job["env"]["CONCORD_ENABLE_RECOVERY_PARITY_REPAIR"], "1")
                self.assertEqual(c["failed_node_ids"], [] if save else [0])
                self.assertEqual(json.loads(job["env"]["AE_JOB"])["case"], c)

    def test_recovery_only_filter(self):
        _, cluster, config = resolve("l20", "--models", "14B", "--experiments", "recovery")
        cases = common.cases(config)
        self.assertEqual(len(cases), 2)
        self.assertTrue(all(c["model"] == "14b" for c in cases))
        self.assertEqual([w["phases"] for w in controller.execution_plan(config,cases)],
                         [["prepare", "hw1"], ["prepare", "hw1"]])

    def test_step_alignment_and_first_layer(self):
        with tempfile.TemporaryDirectory() as tmp, patch("entry.os") as env:
            env.environ = {"RANK": "0"}
            obs = Observer(dict(output=tmp, case=dict(figure="fig16"), failed_ranks=[0],
                                first_measured_iteration=3, measured_repeats=5))
            obs.record_next_save_step(3, 99, False)
            for i in range(3, 8):
                obs.samples.append(dict(iteration=i, metrics={}, sources={}))
                obs.record_next_save_step(i+1, i+0.25, False)
            self.assertEqual([s["metrics"]["next_iteration_s"] for s in obs.samples],
                             [3.25, 4.25, 5.25, 6.25, 7.25])
            with self.assertRaisesRegex(RuntimeError, "misaligned"):
                obs.record_next_save_step(8, 1., True)
            obs.core_start = 10.
            with self.assertRaisesRegex(RuntimeError, "first-layer"):
                obs.record_recovery_step(10.1, 12.)
            obs.recovery_started = True
            obs.record_summary("recovery_first_layer_start", dict(present=True, elapsed_s=.5))
            obs.record_recovery_step(10.1, 12.)
            self.assertEqual(obs.metrics["next_iteration_s"], 1.5)

    def test_end_to_end_isolation_report_and_cleanup(self):
        args, cluster, config = resolve("a800", "--mock-data")
        cases = [dict(c, repeats=[], status="pending") for c in common.cases(config)]
        state = dict(schema=2, status="running", config=config, cases=cases, platform="A800",
                     simulation=True, physical_nodes=1, cluster=cluster, smoke=True)
        built = dict(repositories={str(n["id"]):"/repo" for n in cluster["nodes"]})
        calls = []
        def execute(_cluster, payloads, raw):
            meta = json.loads(payloads["0"]["env"]["AE_JOB"])
            c = meta["case"]
            calls.append((c["async_parity"], c["operation"], meta["checkpoint"]))
            records = []
            for rank in range(4):
                t = 3. if c["async_parity"] == "on" else 4.
                if c["operation"] == "save":
                    metrics = dict(save_ready_s=t, iteration_with_save_s=11., next_iteration_s=t+rank)
                else:
                    metrics = dict(recovery_s=t, next_iteration_s=t+1) if rank == 0 else dict(next_iteration_s=99.)
                records.append(dict(schema=2, phase=meta["phase"], case=c["id"], rank=rank, world=4,
                    affected=rank in meta["failed_ranks"], status="completed", timing_protocol="core-pipeline-v1",
                    samples=[dict(repeat=i, metrics=metrics) for i in range(1,6)]))
            return records

        with tempfile.TemporaryDirectory() as tmp, patch.object(controller, "execute_phase", side_effect=execute), \
                patch.object(controller, "parallel") as clean, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            controller.execute_workloads(state, args, cluster, config, built, {"digest":"test"}, out)
            self.assertEqual(clean.call_count, 2)
            self.assertEqual([c[:2] for c in calls], [("off","save"), ("off","hw1"), ("on","save"), ("on","hw1")])
            self.assertEqual(calls[0][2], calls[1][2])
            self.assertEqual(calls[2][2], calls[3][2])
            self.assertNotEqual(calls[0][2], calls[2][2])
            def rows(name):
                with (out/name).open(encoding="utf-8") as f:
                    return list(csv.DictReader(f))
            self.assertFalse((out/"figures").exists())
            self.assertEqual(len(rows("samples.csv")), 40)
            self.assertEqual(len(rows("summary.csv")), 8)
            paired = rows("fig16.csv")
            self.assertEqual(len(paired), 4)
            self.assertEqual(float(paired[0]["reduction_pct"]), 25.)
            self.assertEqual(float(paired[1]["on_mean_s"]), 6.)
            self.assertEqual(float(paired[3]["on_mean_s"]), 4.)
            cases[-1]["repeats"].pop()
            common.write_json(out/"manifest.json", state)
            report.report(out)
            self.assertEqual(rows("fig16.csv")[-1]["reduction_pct"], "")
            self.assertEqual(rows("fig16.csv")[-1]["on_status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
