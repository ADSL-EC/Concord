"""Offline Figure 13 matrix, checkpoint and reporting tests."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import cleanup_l20
import coding
import common
import controller
import plot
import report


def profile(*extra):
    args = coding.parse_args(["--dry-run", "--cluster", "AE/configs/cluster16.example.json", *extra])
    cluster, config = coding.resolve(args)
    return args, cluster, config


class CodingTests(unittest.TestCase):
    def test_layouts_and_flags(self):
        args, cluster, config = profile()
        self.assertEqual(args.run_id, "l20-fig13")
        self.assertEqual(len(cluster["nodes"]), 8)
        cases = common.cases(config)
        self.assertEqual(len(cases), 15)
        self.assertFalse(controller.baseline_models(cases))
        groups = common.workload_groups(cases)
        self.assertEqual(len(groups), 5)
        for group, (k, m) in zip(groups, [(2,2), (4,2), (6,2), (2,3), (2,4)]):
            self.assertEqual([c["operation"] for c in group["cases"]], ["save", "sw", "hw1"])
            for c in group["cases"]:
                self.assertEqual((c["coding_group_nodes"], c["coding_k"], c["coding_m"]), (8, k, m))
                self.assertEqual(c["storage_multiplier"], (k+m)/k)
                phase = "save" if c["operation"] == "save" else "measure"
                job = common.job(cluster, config, c, cluster["nodes"][-1], "/repo", args.run_id, 1, phase, 26000)
                argv = job["argv"]
                for flag, value in (("--concord-n", 8), ("--concord-k", k), ("--concord-m", m),
                                    ("--nnodes", 8), ("--pipeline-model-parallel-size", 8),
                                    ("--tensor-model-parallel-size", 8)):
                    self.assertEqual(argv[argv.index(flag)+1], str(value))
                self.assertIn("--concord-layer-exchange-encode", argv)
                self.assertIn("--concord-async-parity", argv)
                self.assertEqual("--concord-recovery-async-parity" in argv, c["operation"] == "hw1")
                self.assertEqual("--ft-inprocess-recovery-software-failure" in argv, c["operation"] == "sw")
                meta = json.loads(job["env"]["AE_JOB"])
                self.assertEqual(meta["expected_world"], 64)
                self.assertEqual(meta["failed_ranks"], [] if phase=="save" else list(range(8)))

    def test_single_and_invalid_layouts(self):
        args, cluster, config = profile("--k", "2", "--m", "4")
        self.assertEqual(args.run_id, "l20-fig13-k2-m4")
        self.assertEqual(len(common.cases(config)), 3)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in (("--k","2"), ("--m","2"), ("--k","6","--m","3")):
                with self.assertRaises(SystemExit):
                    profile(*flags)
        with self.assertRaises(ValueError):
            profile("--cluster", "AE/configs/cluster.example.json")
        config["experiments"][0]["operations"] = ["hw2"]
        with self.assertRaises(ValueError):
            common.cases(config)

    def test_workflow_and_results(self):
        args, cluster, config = profile()
        state = dict(config=config, cluster=cluster, platform="L20", status="running",
                     cases=[dict(c, repeats=[], status="pending") for c in common.cases(config)])
        built = dict(repositories={str(i): "/repo" for i in range(8)})
        calls = []

        def execute(_, payloads, raw):
            meta = json.loads(payloads["0"]["env"]["AE_JOB"])
            case = meta["case"]
            calls.append((case["operation"], meta["checkpoint"]))
            self.assertEqual({v["checkpoint"] for v in payloads.values()}, {meta["checkpoint"]})
            records = []
            for rank in range(64):
                t = case["coding_k"] + case["coding_m"]/10
                if case["operation"] == "save":
                    metrics = dict(save_ready_s=t, iteration_with_save_s=99.)
                else:
                    metrics = dict(recovery_s=t/10 if case["operation"]=="sw" else t/2, next_iteration_s=99.)
                records.append(dict(schema=2, phase=meta["phase"], case=case["id"], rank=rank, world=64,
                    affected=rank in meta["failed_ranks"], status="completed", timing_protocol="core-pipeline-v1",
                    samples=[dict(repeat=i, metrics=metrics) for i in range(1,6)]))
            return records

        with tempfile.TemporaryDirectory() as tmp, patch.object(controller, "execute_phase", side_effect=execute), \
                patch.object(controller, "parallel") as clean, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            controller.execute_workloads(state, args, cluster, config, built, {"digest":"test"}, out)
            self.assertEqual(len(calls), 15)
            self.assertEqual(len(set(p for _,p in calls)), 5)
            self.assertEqual(clean.call_count, 5)
            for i in range(0,15,3):
                self.assertEqual(calls[i:i+3], [(op, calls[i][1]) for op in ("save", "sw", "hw1")])
            for name, count in [("summary.csv",15), ("samples.csv",75), ("fig13.csv",5)]:
                with (out/name).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
            rows = plot.read_rows(out, "coding", "l20")
            self.assertAlmostEqual(float(rows[-1]["save_s"]), 2.4)
            self.assertAlmostEqual(float(rows[-1]["sw_s"]), .24)
            self.assertAlmostEqual(float(rows[-1]["hw1_s"]), 1.2)
            if importlib.util.find_spec("matplotlib"):
                plot.render_run(out, "coding")
                for ext in ("pdf","png"):
                    self.assertGreater((out/"figures"/("fig13."+ext)).stat().st_size, 1000)
            state["cases"][-1]["repeats"].pop()
            common.write_json(out/"manifest.json", state)
            report.report(out)
            last = plot.read_rows(out, "coding")[-1]
            self.assertEqual((last["hw1_status"], last["hw1_s"]), ("incomplete",""))

    def test_cleanup_uses_only_eight_workers(self):
        args, cluster, config = profile()
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp).resolve()
            state = dict(platform="L20", cluster=cluster, config=config, source=dict(digest="a"*64))
            common.write_json(results/args.run_id/"manifest.json", state)
            args.scale_cluster, args.all = args.cluster, True
            # Python 3.11 on Windows lacks Path.is_mount(). The fixture is a temp directory.
            with patch.object(type(results), "is_mount", return_value=False) if sys.platform == "win32" else contextlib.nullcontext():
                targets, owners, _ = cleanup_l20.plan(args, results, cleanup_l20.DEFAULT_RUNS, "test")
            self.assertEqual(list(owners), ["l20-fig13"])
            self.assertEqual({host for host, _ in targets}, {n["ssh_host"] for n in cluster["nodes"]})
            state["cluster"]["nodes"][0]["ssh_host"] = "unexpected"
            common.write_json(results/args.run_id/"manifest.json", state)
            with self.assertRaisesRegex(ValueError, "Inventory mismatch"):
                cleanup_l20.plan(args, results, cleanup_l20.DEFAULT_RUNS, "test")
