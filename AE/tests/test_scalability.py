"""Offline scalability checks; no SSH, CUDA or cloud operations."""
import argparse
import ast
import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import common
import controller
import report
import scalability


class ScalabilityTests(unittest.TestCase):
    def setUp(self):
        self.inventory = common.read_json(common.ROOT/"AE/configs/cluster16.example.json")
        self.spec = common.read_json(common.ROOT/"AE/configs/scalability.example.json")
        self.plans, _ = scalability.profiles(self.inventory, self.spec, [4, 8, 16])

    def test_fixed_model_uniformly_divides_all_scales(self):
        plans, model = scalability.profiles(self.inventory, self.spec, [16, 4, 8])
        self.assertEqual([p["nodes"] for p in plans], [4, 8, 16])
        self.assertEqual(model, dict(layers=64, hidden_size=4096, attention_heads=32))
        for p in plans:
            self.assertEqual(p["config"]["models"]["14b"], model)
            self.assertEqual(model["layers"] % p["nodes"], 0)
            self.assertEqual(p["config"]["parallelism"]["pp"], p["nodes"])
        for sizes in ([], [4, 4], [2]):
            with self.assertRaises(ValueError): scalability.profiles(self.inventory, self.spec, sizes)

    def test_default_sizes_follow_inventory_and_explicit_selection_is_exact(self):
        for count, expected in [(4, [4]), (8, [4, 8]), (16, [4, 8, 16])]:
            inventory = dict(self.inventory, nodes=self.inventory["nodes"][:count])
            for selection, sizes in [(None, expected), ([count], [count])]:
                plans, _ = scalability.profiles(inventory, self.spec, selection)
                self.assertEqual([p["nodes"] for p in plans], sizes)
                for plan in plans:
                    self.assertEqual(plan["cluster"]["nodes"], inventory["nodes"][:plan["nodes"]])
                    self.assertEqual(plan["config"]["parallelism"]["pp"], plan["nodes"])
        with self.assertRaisesRegex(ValueError, "only 8"):
            scalability.profiles(self.plans[1]["cluster"], self.spec, [4, 16])
        with self.assertRaisesRegex(ValueError, "at least 4"):
            scalability.profiles(dict(self.inventory, nodes=[]), self.spec, None)

    def test_coding_and_failure_layouts(self):
        for p in self.plans:
            n = p["nodes"]
            for c in common.cases(p["config"]):
                if c["scheme"] in ("basic_ec", "concord"):
                    self.assertEqual((c["coding_k"], c["coding_m"]), (n-2, 2))
                    self.assertAlmostEqual(c["storage_multiplier"], n/(n-2))
                else:
                    self.assertEqual(c["coding_group_nodes"], 4)
                if c["scheme"] == "eccheck":
                    groups = n//4
                    expected = {"save": [], "sw": list(range(groups, 2*groups)), "hw1": [2*groups]}[c["operation"]]
                    self.assertEqual(c["failed_node_ids"], expected)
                j = common.job(p["cluster"], p["config"], c, p["cluster"]["nodes"][-1], "/repo", "test", 1,
                               "save" if c["operation"] == "save" else "measure", 26000)
                metadata = json.loads(j["env"]["AE_JOB"])
                self.assertEqual(metadata["expected_world"], n*8)
                self.assertEqual(metadata["failed_ranks"], [8*h+g for h in c["failed_node_ids"] for g in range(8)])
                self.assertEqual(j["argv"][j["argv"].index("--nnodes")+1], str(n))

    def test_scaling_flags_exist_in_submission_parser(self):
        tree = ast.parse((common.ROOT/"megatron/training/arguments.py").read_text(encoding="utf-8"))
        flags = {a.value for call in ast.walk(tree) if isinstance(call, ast.Call)
                 and isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument"
                 for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--")}
        for p in self.plans:
            for c in common.cases(p["config"]):
                for phase in (["save"] if c["operation"] == "save" else ["prepare", "measure"]):
                    argv = common.job(p["cluster"], p["config"], c, p["cluster"]["nodes"][0], "/repo", "test", 1, phase, 26000)["argv"]
                    start = argv.index("/repo/AE/scripts/entry.py")+1
                    self.assertTrue({a for a in argv[start:] if a.startswith("--")} <= flags)
                    if c["scheme"] == "concord":
                        self.assertEqual(argv[argv.index("--concord-k")+1], str(p["nodes"]-2))
                    if c["scheme"] == "basic_ec":
                        self.assertEqual(argv[argv.index("--basic-ec-rs-k")+1], str(p["nodes"]-2))

    def test_build_inventory_prefix_must_match(self):
        self.assertTrue(controller.compatible_cluster(self.inventory, self.plans[0]["cluster"]))
        changed = copy.deepcopy(self.plans[0]["cluster"])
        changed["nodes"][1]["gid_index"] += 1
        self.assertFalse(controller.compatible_cluster(self.inventory, changed))
        self.assertFalse(controller.compatible_cluster(self.plans[0]["cluster"], self.inventory))

    def test_dry_run_outside_repository_no_ssh_or_output_files(self):
        with tempfile.TemporaryDirectory(prefix="ae scale outside with spaces ") as tmp:
            command = [sys.executable, str(common.ROOT/"AE/scripts/scalability.py"), "--cluster",
                       "AE/configs/cluster16.example.json", "--run-id", "offline-scale", "--dry-run"]
            result = subprocess.run(command, cwd=tmp, text=True, capture_output=True, encoding="utf-8", check=True)
            plan = json.loads(result.stdout)
            self.assertFalse(plan["ssh_executed"])
            self.assertEqual([len(s["cases"]) for s in plan["scales"]], [15, 15, 15])
            self.assertEqual(list(Path(tmp).iterdir()), [])
        args = argparse.Namespace(build=False, build_manifest=None, cluster=str(common.ROOT/"AE/configs/cluster16.example.json"),
            config=str(common.ROOT/"AE/configs/scalability.example.json"), nodes=[4, 8, 16],
            schemes=None, run_id="offline-scale", dry_run=True)
        with patch.object(controller, "remote", side_effect=AssertionError("SSH forbidden")), contextlib.redirect_stdout(io.StringIO()):
            scalability.run(args)

    def test_all_sixteen_workers_can_rendezvous(self):
        barrier = threading.Barrier(16, timeout=5)
        def worker(cluster, node, action, stdin):
            barrier.wait()
            return node["id"]
        with patch.object(controller, "remote", side_effect=worker):
            results = controller.parallel(self.inventory, {i: {} for i in range(16)})
        self.assertEqual(set(results.values()), set(range(16)))

    def test_top_level_dispatch_builds_once_and_shares_one_lock(self):
        for count, selection, expected in [(16, [4, 8, 16], [4, 8, 16]), (8, None, [4, 8]),
                                           (16, [8], [8]), (8, [8], [8]), (16, [4, 8], [4, 8])]:
            with self.subTest(count=count, selection=selection):
                self.check_dispatch(count, selection, expected)

    def check_dispatch(self, count, selection, expected):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inventory = copy.deepcopy(self.inventory)
            inventory["nodes"] = inventory["nodes"][:count]
            for n in inventory["nodes"]:
                n["control_ip"] = f"10.0.0.{n['id']+1}"
                n["checkpoint_ips"] = [n["control_ip"]]*8
            common.write_json(root/"inventory.json", inventory)
            common.write_json(root/"spec.json", self.spec)
            source = dict(digest="offline-fixture", git_commit="fixture")
            calls = []
            def build(args):
                cluster = common.read_json(args.cluster)
                self.assertEqual(len(cluster["nodes"]), max(expected))
                path = root/"built.json"
                common.write_json(path, dict(status="built", cluster=cluster, source=source))
                return path
            def run(args):
                cluster = common.read_json(args.cluster)
                calls.append((len(cluster["nodes"]), args.lock_token, args.build_manifest))
            args = argparse.Namespace(cluster=str(root/"inventory.json"), config=str(root/"spec.json"),
                nodes=selection, schemes=None, run_id="dispatch", dry_run=False,
                resume=False, build=True, build_manifest=None, keep_checkpoints=False)
            with patch.object(scalability, "ROOT", root), patch.object(controller, "snapshot", return_value=(source,b"")), \
                 patch.object(controller, "build", side_effect=build) as build_mock, \
                 patch.object(controller, "run", side_effect=run), \
                 patch.object(controller, "acquire") as acquire, patch.object(controller, "release") as release, \
                 contextlib.redirect_stdout(io.StringIO()):
                scalability.run(args)
            build_mock.assert_called_once()
            acquire.assert_called_once(); release.assert_called_once()
            self.assertEqual(len(acquire.call_args.args[0]["nodes"]), max(expected))
            self.assertEqual([c[0] for c in calls], expected)
            self.assertEqual({c[1] for c in calls}, {acquire.call_args.args[1]})
            self.assertEqual({c[2] for c in calls}, {str(root/"built.json")})
            self.assertEqual(common.read_json(root/"AE/results/dispatch/manifest.json")["status"], "completed")

    def test_parent_report_keeps_scale_statistics_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            children = []
            for p in self.plans:
                n = p["nodes"]; directory = root/f"n{n}"; directory.mkdir()
                c = dict(common.cases(p["config"])[0], status="completed", repeats=[
                    dict(repeat=i, attempt="test", status="completed", validation="fixture",
                         timing_protocol="core-pipeline-v1", metrics=dict(save_ready_s=n+i, iteration_with_save_s=n+i+1)) for i in range(1, 6)])
                common.write_json(directory/"manifest.json", dict(platform="L20", status="completed", config=p["config"], cases=[c]))
                children.append(dict(nodes=n, run_id=f"n{n}", run_dir=str(directory), status="completed"))
            common.write_json(root/"manifest.json", dict(kind="scalability", model=self.spec["model"], children=children))
            with patch("plot.render_run") as render:
                rows = report.report(root, plots=True)
                render.assert_called_once_with(root, "scale")
            rows = [r for r in rows if r["metric"] == "save_ready_s"]
            self.assertEqual([float(r["mean_s"]) for r in rows], [7, 11, 19])
            self.assertEqual([int(r["n"]) for r in rows], [5, 5, 5])
            with (root/"samples.csv").open() as f: self.assertEqual(len(list(csv.DictReader(f))), 30)


if __name__ == "__main__": unittest.main()
