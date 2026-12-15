"""Offline protocol tests. Never opens SSH or imports the training stack."""
import argparse
import ast
import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
import sys
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common
import controller
import entry
import e2e
import scalability
import node
import plot
import report


class E2ETests(unittest.TestCase):
    def test_missing_or_timed_out_inventory_command_is_nonfatal(self):
        with patch.object(node.subprocess, "run", side_effect=FileNotFoundError("rdma absent")):
            value = node.diagnostic(["rdma", "link"])
        self.assertFalse(value["available"])
        self.assertIsNone(value["code"])
        with patch.object(node.subprocess, "run", side_effect=subprocess.TimeoutExpired(["rdma"], 20)):
            self.assertIsNone(node.diagnostic(["rdma", "link"])["available"])

    def test_recovery_restores_original_scheduler_despite_larger_dataset_budget(self):
        from types import SimpleNamespace
        source = ast.parse((common.ROOT/"megatron/core/optimizer_param_scheduler.py").read_text())
        source.body = [n for n in source.body if not (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("megatron"))]
        namespace = dict(MegatronOptimizer=object, log_single_rank=lambda *a, **kw: None)
        exec(compile(source, "optimizer_param_scheduler.py", "exec"), namespace)
        def scheduler(steps, restore):
            return namespace["OptimizerParamScheduler"](SimpleNamespace(param_groups=[{}]),
                init_lr=0., max_lr=5e-5, min_lr=1e-5, lr_warmup_steps=10,
                lr_decay_steps=320000, lr_decay_style="cosine", start_wd=.01, end_wd=.01,
                wd_incr_steps=steps, wd_incr_style="constant", use_checkpoint_opt_param_scheduler=restore)
        saved = scheduler(144, False).state_dict()
        with self.assertRaisesRegex(AssertionError, "256.*144"):
            scheduler(256, False).load_state_dict(saved)
        restored = scheduler(256, True); restored.load_state_dict(saved)
        self.assertEqual(restored.wd_incr_steps, 144)
        c = self.case()
        argv = common.job(self.cluster,self.config,c,self.cluster["nodes"][0],"/repo","run",1,"measure",26000)["argv"]
        self.assertIn("--use-checkpoint-opt_param-scheduler", argv)

    def test_resume_traceback_is_not_embedded_in_worker_arguments(self):
        c = dict(self.case(), status="failed", error="x"*300000,
                 repeats=[dict(status="failed", error="y"*300000)])
        payload = common.job(self.cluster,self.config,c,self.cluster["nodes"][0],"/repo","run",1,"measure",26000)
        metadata = json.loads(payload["env"]["AE_JOB"])
        self.assertLess(len(payload["env"]["AE_JOB"]), 10000)
        self.assertNotIn("error", metadata["case"])
        self.assertNotIn("repeats", metadata["case"])
        self.assertEqual(metadata["case"]["id"], c["id"])

    def setUp(self):
        self.cluster = common.read_json(common.ROOT/"AE/configs/cluster.example.json")
        self.config = common.read_json(common.ROOT/"AE/configs/e2e.example.json")

    def case(self, scheme="concord", operation="hw1"):
        return next(c for c in common.cases(self.config) if c["scheme"] == scheme and c["operation"] == operation)

    def test_matrix_and_unsupported_case(self):
        matrix = common.cases(self.config)
        self.assertEqual(len(matrix), 50)
        self.assertEqual(sum(c["unsupported"] for c in matrix), 1)
        self.assertEqual(next(c for c in matrix if c["unsupported"])["scheme"], "gemini2")

    def test_distinct_cpu_sets_and_placeholders(self):
        with self.assertRaisesRegex(ValueError, "placeholders"):
            common.validate(self.cluster, self.config, real=True)
        for n in self.cluster["nodes"]:
            n["control_ip"] = f"10.0.0.{n['id']+1}"
            n["checkpoint_ips"] = [n["control_ip"]]*8
        common.validate(self.cluster, self.config, real=True)
        self.cluster["nodes"][0]["cpu_sets_by_local_rank"][1] = self.cluster["nodes"][0]["cpu_sets_by_local_rank"][0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            common.validate(self.cluster, self.config, real=True)

    def test_mock_data_rejected_in_main(self):
        for n in self.cluster["nodes"]:
            n["control_ip"] = "10.0.0." + str(n["id"]+1)
            n["checkpoint_ips"] = [n["control_ip"]]*8
        self.config["training"]["mock_data"] = True
        with self.assertRaisesRegex(ValueError, "smoke"):
            common.validate(self.cluster, self.config, real=True)

    def test_generated_commands_match_submission_parser(self):
        parser_source = common.ROOT/"megatron/training/arguments.py"
        flags = set()
        for call in ast.walk(ast.parse(parser_source.read_text(encoding="utf-8"))):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument":
                flags.update(a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--"))
        for c in common.cases(self.config):
            if c["unsupported"]: continue
            for phase in (["save"] if c["operation"] == "save" else ["prepare", "measure"]):
                j = common.job(self.cluster, self.config, c, self.cluster["nodes"][0], "/workspace/test", "run", 1, phase, 26000)
                argv = j["argv"]; start = argv.index("/workspace/test/AE/scripts/entry.py")+1
                for arg in argv[start:]:
                    if arg.startswith("--"): self.assertIn(arg, flags, (c, phase, arg))
                self.assertNotIn("--async-save", argv)
                self.assertEqual(argv[argv.index("--seq-length")+1], "1024")
                self.assertEqual(argv[argv.index("--global-batch-size")+1], "16")
                self.assertNotIn("--mock-data", argv)

    def test_eccheck_physical_failure_roles(self):
        self.assertEqual(common.failed_nodes(self.case("eccheck", "sw")), [1])
        self.assertEqual(common.failed_nodes(self.case("eccheck", "hw1")), [2])
        c = self.case("eccheck", "hw2")
        j = common.job(self.cluster, self.config, c, self.cluster["nodes"][0], "/repo", "test", 1, "measure", 26000)
        metadata = json.loads(j["env"]["AE_JOB"])
        self.assertEqual(metadata["failed_ranks"], list(range(8, 24)))
        self.assertEqual(j["argv"][j["argv"].index("--eccheck-rig-remap-offset")+1], "0")

    def records(self, c, world=32):
        return [dict(rank=i, world=world, phase="measure", status="completed", case=c["id"], repeat=1,
            affected=i<8, metrics=dict(next_iteration_s=2+i/100, recovery_s=1+i/100)) for i in range(world)]

    def test_aggregate_requires_complete_finite_rank_set(self):
        c = self.case()
        records = self.records(c)
        values = controller.aggregate(records, 32, c, 1)
        self.assertAlmostEqual(values["next_iteration_s"], 2.31)
        self.assertAlmostEqual(values["recovery_s"], 1.07)
        self.assertNotIn("wasted_time_s", values)
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            controller.aggregate(records[:-1], 32, c, 1)
        records[0]["metrics"]["next_iteration_s"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid timing"):
            controller.aggregate(records, 32, c, 1)

    def test_missing_affected_measurement_is_not_zero(self):
        c = self.case(); records = self.records(c)
        del records[0]["metrics"]["recovery_s"]
        with self.assertRaisesRegex(ValueError, "Missing metric"):
            controller.aggregate(records, 32, c, 1)

    def test_statistics_five_cycles(self):
        s = report.stats([1, 2, 3, 4, 5])
        self.assertEqual(s["mean_s"], 3)
        self.assertAlmostEqual(s["ci95_high_s"], 4.9632431615, places=7)
        with self.assertRaises(ValueError): report.stats([1])

    def report_fixture(self, directory, complete=True):
        c = dict(self.case("gemini2", "save"), status="completed" if complete else "failed", repeats=[])
        for i in range(1, 6 if complete else 5):
            c["repeats"].append(dict(repeat=i, attempt="test", status="completed", validation="fixture", timing_protocol="core-pipeline-v1",
                                     metrics=dict(save_ready_s=float(i), iteration_with_save_s=float(i+2))))
        common.write_json(directory/"manifest.json", dict(platform="L20", smoke=True, status=c["status"], config=self.config, cases=[c]))

    def test_report_does_not_average_failed_or_partial_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.report_fixture(directory, complete=False)
            rows = report.report(directory, plots=False)
            self.assertTrue(all("mean_s" not in r for r in rows))
            self.report_fixture(directory)
            rows = report.report(directory, plots=False)
            self.assertEqual(rows[0]["n"], 5)
            self.assertIn("L20", (directory/"README.md").read_text())
            with (directory/"samples.csv").open() as f: self.assertEqual(len(list(csv.DictReader(f))), 10)

    def test_dry_run_never_connects_or_creates_remote_work(self):
        args = argparse.Namespace(cluster=str(common.ROOT/"AE/configs/cluster.example.json"),
            config=str(common.ROOT/"AE/configs/e2e.example.json"), experiments=["saving"], models=["14b"],
            schemes=["concord"], run_id="offline-test", dry_run=True)
        with patch.object(controller, "remote", side_effect=AssertionError("SSH forbidden")), contextlib.redirect_stdout(io.StringIO()) as output:
            controller.run(args)
        plan = json.loads(output.getvalue())
        self.assertFalse(plan["ssh_executed"])
        self.assertEqual(len(plan["cases"]), 1)
        self.assertEqual([b["model"] for b in plan["training_baselines"]], ["14b"])

    def test_cleanup_rejects_root_and_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            for target in (tmp, str(Path(tmp).parent)):
                with self.assertRaisesRegex(RuntimeError, "Refusing"):
                    node.cleanup(dict(checkpoint_root=tmp, checkpoint=target))

    def test_source_manifest_excludes_local_settings_and_outputs(self):
        source, _ = controller.snapshot()
        self.assertIn("AE/scripts/entry.py", source["files"])
        self.assertFalse(any(n.endswith(".local.json") or n.startswith("AE/results/") or n.startswith("AE/build/") for n in source["files"]))

    def test_native_last_layer_endpoint_is_used_instead_of_first_layer(self):
        from entry import Observer
        observer = Observer.__new__(Observer)
        observer.job = dict(case=dict(scheme="concord", operation="hw1"), failed_ranks=[0])
        observer.rank = 0; observer.recovery_started = True; observer.sample_index = 1
        observer.metrics = {}; observer.sources = {}; observer.emit = lambda *a, **kw: None
        observer.record_summary("recovery_first_layer_start", dict(present=True, elapsed_s=0.2))
        self.assertNotIn("recovery_s", observer.metrics)
        observer.record_summary("concord_model_h2d", dict(model_h2d_timed_layers=10, model_h2d_total_layers=10,
                                model_h2d_done_s=0.7, model_h2d_span_s=0.4))
        self.assertEqual(observer.metrics["recovery_s"], 0.7)
        self.assertEqual(observer.metrics["recovery_to_first_layer_s"], 0.2)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            observer.record_summary("concord_model_h2d", dict(model_h2d_timed_layers=9, model_h2d_total_layers=10))
        observer.rank = 1
        observer.record_summary("concord_model_h2d", dict(model_h2d_timed_layers=10, model_h2d_total_layers=10,
                                model_h2d_done_s=100, model_h2d_span_s=100))
        self.assertEqual(observer.metrics["recovery_s"], 0.7)

    def test_shared_checkpoint_and_native_repeats(self):
        selected = [c for c in common.cases(self.config) if c["model"] == "14b" and c["scheme"] == "concord"]
        self.assertEqual(len(common.workload_groups(selected)), 1)
        save = next(c for c in selected if c["operation"] == "save")
        shared = "/dev/shm/ae/run/14b-concord/generation-test"
        j = common.job(self.cluster, self.config, save, self.cluster["nodes"][0], "/repo", "run", 1, "save", 26000, checkpoint=shared)
        meta = json.loads(j["env"]["AE_JOB"])
        self.assertEqual(meta["first_measured_iteration"], 3)
        self.assertEqual(meta["measured_repeats"], 5)
        self.assertEqual(j["argv"][j["argv"].index("--train-iters")+1], "9")
        for c in selected:
            if c["operation"] == "save": continue
            j = common.job(self.cluster, self.config, c, self.cluster["nodes"][0], "/repo", "run", 1, "measure", 26000, checkpoint=shared)
            self.assertEqual(j["checkpoint"], shared)
            self.assertEqual(j["argv"][j["argv"].index("--ft-inprocess-recovery-repeat")+1], "5")
            self.assertGreaterEqual(int(j["argv"][j["argv"].index("--train-iters")+1]), 8+2+5)
        with self.assertRaisesRegex(ValueError, "Unknown AE phase"):
            common.job(self.cluster, self.config, save, self.cluster["nodes"][0], "/repo", "run", 1, "validate", 26000)

    def test_training_selection_and_command(self):
        matrix = common.cases(self.config)
        self.assertEqual(controller.baseline_models(matrix), ["10b", "14b", "20b"])
        self.assertEqual(controller.baseline_models([c for c in matrix if c["operation"]=="hw2"]), ["14b"])
        self.assertEqual(controller.baseline_models([c for c in matrix if c["unsupported"]]), [])
        for figure in ("fig12", "fig16"):
            self.assertEqual(controller.baseline_models([dict(c, figure=figure) for c in matrix]), [])
        job = common.job(self.cluster, self.config, common.training_case("14b"), self.cluster["nodes"][0],
                         "/repo", "test", 1, "train", 26000)
        argv = job["argv"]
        self.assertEqual(argv[argv.index("--train-iters")+1], "7")
        self.assertIn("--fp16", argv)
        self.assertIn("--sequence-parallel", argv)
        self.assertFalse({"--load", "--save", "--use-rdma", "--use-concord", "--use-gemini-replicas",
                          "--use-basic-ec", "--use-eccheck", "--save-interval"}.intersection(argv))

    def test_training_observer_skips_warmup_and_requires_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(entry, "os") as system:
            system.environ = {"RANK": "0"}
            obs = entry.Observer(dict(output=tmp, first_measured_iteration=3, measured_repeats=5))
            args = argparse.Namespace(curr_iteration=0)
            syncs = []
            step = obs.training_step(lambda skip: (None, skip), lambda: args, lambda: syncs.append(args.curr_iteration))
            for i in range(7):
                args.curr_iteration = i
                step(False)
            self.assertEqual(syncs, [2,2,3,3,4,4,5,5,6,6])
            self.assertEqual([s["repeat"] for s in obs.samples], [1,2,3,4,5])
            with self.assertRaisesRegex(RuntimeError, "skipped"):
                step(True)

    def test_resume_between_models_shares_baselines_across_schemes(self):
        selected = [dict(c, status="pending", repeats=[]) for c in common.cases(self.config)
                    if c["operation"] == "save" and c["model"] in ("10b", "14b")]
        state = dict(status="running", cases=selected, config=self.config)
        jobs = []
        def execute(cluster, payloads, raw):
            meta = json.loads(payloads["0"]["env"]["AE_JOB"])
            c, phase = meta["case"], meta["phase"]
            jobs.append(c["id"])
            if jobs == ["train-10b", "train-14b"]:
                raise RuntimeError("simulated interruption")
            values = (dict(training_s={"10b": 2., "14b": 4.}[c["model"]]) if phase == "train"
                      else dict(save_ready_s=1., iteration_with_save_s=999.))
            return [dict(schema=2, rank=r, world=32, timing_protocol="core-pipeline-v1", phase=phase,
                         case=c["id"], status="completed", affected=False,
                         samples=[dict(repeat=i, metrics=values) for i in range(1,6)]) for r in range(32)]
        args = argparse.Namespace(run_id="resume", keep_checkpoints=False)
        built = dict(repositories={str(n["id"]): "/repo" for n in self.cluster["nodes"]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(controller, "execute_phase", side_effect=execute), \
             patch.object(controller, "parallel"), contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            params = (args, self.cluster, self.config, built, dict(digest="test"), directory)
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                controller.execute_workloads(state, *params)
            state = common.read_json(directory/"manifest.json")
            controller.execute_workloads(state, *params)
            self.assertEqual([j for j in jobs if j.startswith("train-")], ["train-10b", "train-14b", "train-14b"])
            rows = plot.read_rows(directory, "main", "l20")
            fig09 = next(plot.main_panels(rows))[2]
            self.assertEqual(fig09[0][2], [[(3.,0.)]*5, [(5.,0.)]*5])

    def test_one_baseline_then_save_three_recovery_jobs_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            selected = [dict(c, status="pending", repeats=[]) for c in common.cases(self.config)
                        if c["model"] == "14b" and c["scheme"] == "concord"]
            state = dict(status="running", platform="L20", cases=selected, config=self.config)
            jobs = []
            def execute(cluster, payloads, raw):
                metadata = json.loads(payloads["0"]["env"]["AE_JOB"])
                jobs.append((metadata["phase"], metadata["case"]["operation"], metadata["checkpoint"]))
                c = metadata["case"]
                if metadata["phase"] == "train":
                    return [dict(schema=2, rank=r, world=32, phase="train", case=c["id"], status="completed",
                                 samples=[dict(repeat=i, metrics=dict(training_s=i if r==i else .5))
                                          for i in range(1,6)]) for r in range(32)]
                metrics = (dict(save_ready_s=1., iteration_with_save_s=3., save_d2h_s=.3, save_net_s=.8, save_encode_s=.1)
                           if metadata["phase"] == "save" else dict(recovery_s=.7, next_iteration_s=2.,
                           recovery_h2d_s=.4, recovery_net_s=.5, recovery_decode_s=.1))
                return [dict(schema=2, timing_protocol="core-pipeline-v1", rank=r, world=32, phase=metadata["phase"], case=c["id"], status="completed",
                             affected=r in metadata["failed_ranks"],
                             samples=[dict(repeat=i, metrics=metrics.copy()) for i in range(1,6)]) for r in range(32)]
            built = dict(repositories={str(n["id"]): "/repo" for n in self.cluster["nodes"]})
            args = argparse.Namespace(run_id="test", keep_checkpoints=False)
            with patch.object(controller, "execute_phase", side_effect=execute), patch.object(controller, "parallel") as parallel, \
                 contextlib.redirect_stdout(io.StringIO()):
                controller.execute_workloads(state, args, self.cluster, self.config, built, dict(digest="test"), directory)
                self.assertEqual(jobs[0], ("train", "train", None))
                self.assertEqual([(p,o) for p,o,_ in jobs[1:]], [("save","save"),("measure","sw"),("measure","hw1"),("measure","hw2")])
                self.assertEqual(len({chpt for _,_,chpt in jobs[1:]}),1)
                parallel.assert_called_once()
                self.assertTrue(all(v["action"] == "cleanup" for v in parallel.call_args.args[1].values()))
                self.assertTrue(all(c["status"] == "completed" and len(c["repeats"]) == 5 for c in selected))
                controller.execute_workloads(state, args, self.cluster, self.config, built, dict(digest="test"), directory)
                self.assertEqual(len(jobs),5)  # completed cases never run again
            with (directory/"training_baseline.csv").open() as stream:
                baseline = list(csv.DictReader(stream))
            self.assertEqual([float(r["training_s"]) for r in baseline], [1,2,3,4,5])
            self.assertEqual({float(r["mean_s"]) for r in baseline}, {3.})
            measured = {c["operation"]: c["repeats"][0]["metrics"] for c in selected}
            self.assertEqual(measured["save"]["iteration_with_save_s"], 4.)
            self.assertEqual(measured["hw2"]["wasted_time_s"], 3.7)
            self.assertEqual(measured["hw2"]["next_iteration_s"], 2.)
            panels = {name: data for name, _, data, _ in plot.main_panels(plot.read_rows(directory, "main"))}
            self.assertEqual(panels["fig11"][1][2], [[(3.7, 0.)]])
            measured["hw2"]["wasted_time_s"] = 999.
            common.write_json(directory/"manifest.json", state)
            regenerated = report.report(directory)
            self.assertEqual(next(r["mean_s"] for r in regenerated if r["metric"]=="wasted_time_s"), 3.7)
            state["training_baselines"]["14b"]["samples_s"].pop()
            common.write_json(directory/"manifest.json", state)
            with self.assertRaisesRegex(ValueError, "Incomplete standalone"):
                report.report(directory)
            with (directory/"breakdown.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),10)
            self.assertTrue(all(r["status"] == "completed" for r in rows))

    def test_recovery_only_prepares_once_and_resume_reuses_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            selected = [dict(c, status="pending", repeats=[]) for c in common.cases(self.config)
                        if c["model"] == "14b" and c["scheme"] == "concord" and c["operation"] in ("sw", "hw1")]
            state = dict(status="running", platform="L20", cases=selected, config=self.config)
            jobs = []; fail_hw = [True]
            def execute(cluster, payloads, raw):
                meta = json.loads(payloads["0"]["env"]["AE_JOB"])
                jobs.append((meta["phase"], meta["case"]["operation"], meta["checkpoint"]))
                if meta["phase"] == "prepare":
                    argv = payloads["0"]["argv"]
                    self.assertEqual(argv[argv.index("--train-iters")+1], "2")
                elif meta["case"]["operation"] == "hw1" and fail_hw[0]:
                    fail_hw[0] = False
                    raise RuntimeError("simulated launch failure")
                return [dict(schema=2, timing_protocol="core-pipeline-v1", rank=r, world=32, phase=meta["phase"], case=meta["case"]["id"], status="completed",
                             affected=r in meta["failed_ranks"], samples=[] if meta["phase"] == "prepare" else
                             [dict(repeat=i, metrics=dict(recovery_s=.7, next_iteration_s=2.)) for i in range(1,6)]) for r in range(32)]
            built = dict(repositories={str(n["id"]): "/repo" for n in self.cluster["nodes"]})
            args = argparse.Namespace(run_id="resume-test", keep_checkpoints=False)
            with patch.object(controller, "execute_phase", side_effect=execute), patch.object(controller, "parallel") as parallel, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    controller.execute_workloads(state, args, self.cluster, self.config, built, dict(digest="test"), directory)
                parallel.assert_not_called()
                self.assertTrue(next(iter(state["workloads"].values()))["checkpoint_ready"])
                controller.execute_workloads(state, args, self.cluster, self.config, built, dict(digest="test"), directory)
                parallel.assert_called_once()
            self.assertEqual([(p,o) for p,o,_ in jobs], [("prepare","save"),("measure","sw"),("measure","hw1"),("measure","hw1")])
            self.assertEqual(len({checkpoint for _,_,checkpoint in jobs}),1)
            self.assertTrue(all(c["status"] == "completed" for c in selected))

    def test_completed_case_with_only_four_samples_has_no_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp); self.report_fixture(directory, complete=False)
            manifest = common.read_json(directory/"manifest.json")
            manifest["cases"][0]["status"] = "completed"
            common.write_json(directory/"manifest.json", manifest)
            rows = report.report(directory, plots=False)
            self.assertTrue(all(r["status"] == "incomplete" and "mean_s" not in r for r in rows))

    def test_python_entry_from_outside_repository_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="ae outside cwd with spaces ") as tmp:
            command = [sys.executable, str(common.ROOT/"AE/scripts/controller.py"), "run",
                       "--cluster", "AE/configs/cluster.example.json", "--config", "AE/configs/e2e.example.json",
                       "--run-id", "outside-cwd", "--experiments", "saving", "--models", "14b", "--dry-run"]
            result = subprocess.run(command, cwd=tmp, capture_output=True, text=True, encoding="utf-8", check=True)
            self.assertEqual(len(json.loads(result.stdout)["cases"]), 5)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            # Absolute paths to external configurations keep their ordinary meaning.
            config = Path(tmp)/"external cluster.json"
            common.write_json(config, self.cluster)
            command[command.index("--cluster")+1] = str(config)
            result = subprocess.run(command, cwd=tmp, capture_output=True, text=True, encoding="utf-8", check=True)
            self.assertFalse(json.loads(result.stdout)["ssh_executed"])

    def test_e2e_platform_and_filters(self):
        for platform, model in (("A800", "2.7B"), ("l20", "14B")):
            args = e2e.parse_args(["--platform", platform, "--models", model, "--schemes", "concord",
                                   "--experiments", "saving", "--run-id", "custom", "--dry-run"])
            machine, config = e2e.resolve(args)
            self.assertEqual(machine["platform"], platform.upper())
            self.assertEqual(args.run_id, "custom")
            self.assertEqual(len(common.cases(config)), 1)
        args = e2e.parse_args(["--cluster", "AE/configs/a800-single.example.json", "--dry-run"])
        self.assertTrue(common.is_local(e2e.resolve(args)[0]))
        self.assertEqual(args.run_id, "a800-main")

    def test_incompatible_platforms_fail_before_launch(self):
        inventory = "AE/configs/a800-single.example.json"
        with self.assertRaisesRegex(ValueError, "platform"):
            e2e.resolve(e2e.parse_args(["--platform", "l20", "--cluster", inventory, "--dry-run"]))
        with self.assertRaisesRegex(ValueError, "L20"):
            scalability.profiles(common.read_json(common.repo_path(inventory)), {}, [4])
        with self.assertRaisesRegex(ValueError, "run_scalability"):
            e2e.resolve(e2e.parse_args(["--cluster", "AE/configs/cluster16.example.json", "--dry-run"]))

    def test_default_inventory_and_existing_run(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(common, "ROOT", Path(tmp)), patch.object(e2e, "ROOT", Path(tmp)):
            self.assertEqual(common.inventory_path(None, "cluster", True).name, "cluster.example.json")
            with self.assertRaisesRegex(ValueError, "cluster.local.json"):
                common.inventory_path(None, "cluster", False)
            local = Path(tmp)/"AE/configs/cluster.local.json"
            common.write_json(local, {})
            self.assertEqual(common.inventory_path(None, "cluster", False), local)
            (Path(tmp)/"AE/results/l20-main").mkdir(parents=True)
            args = e2e.parse_args(["--platform", "l20", "--run-id", "l20-main", "--build"])
            with patch.object(controller, "acquire") as acquire, self.assertRaisesRegex(ValueError, "exists"):
                e2e.execute(args, {}, {})
            acquire.assert_not_called()

    def test_l20_combined_build_and_run(self):
        args = e2e.parse_args(["--platform", "l20", "--models", "14B", "--schemes", "concord",
                               "--build", "--dry-run"])
        cluster, config = e2e.resolve(args)
        with tempfile.TemporaryDirectory() as tmp, patch.object(e2e, "ROOT", Path(tmp)), \
                patch.object(controller, "acquire") as acquire, patch.object(controller, "release") as release, \
                patch.object(controller, "build", return_value="fixture.json") as build, \
                patch.object(controller, "run") as run:
            args.dry_run = False
            e2e.execute(args, cluster, config)
            build.assert_called_once()
            run.assert_called_once()
            request = run.call_args.args[0]
            self.assertEqual(request.run_id, "l20-main")
            self.assertEqual(request.build_manifest, "fixture.json")
            self.assertEqual(request.config, build.call_args.args[0].config)
            self.assertEqual(common.read_json(request.config)["schemes"], ["concord"])
            self.assertEqual({c["model"] for c in common.cases(common.read_json(request.config))}, {"14b"})
            acquire.assert_called_once_with(cluster, request.lock_token, "l20-main")
            release.assert_called_once_with(cluster, request.lock_token)

    def test_shell_entry_from_outside_repository(self):
        env = dict(os.environ, AE_PYTHON=Path(sys.executable).as_posix())
        if os.name == "nt":
            git = shutil.which("git")
            # Start Bash directly so a timeout also closes its output pipes.
            bash = Path(git).parents[1]/"usr/bin/bash.exe" if git else None
            if bash is None or not bash.is_file(): self.skipTest("Git Bash unavailable")
            env["PATH"] = str(bash.parent) + os.pathsep + env["PATH"]
        else:
            bash = shutil.which("bash")
            if not bash: self.skipTest("Bash unavailable")
        with tempfile.TemporaryDirectory(prefix="ae shell cwd with spaces ") as tmp:
            help_text = subprocess.run([str(bash), "--noprofile", "--norc", (common.ROOT/"AE/plot.sh").as_posix(), "--help"],
                cwd=tmp, env=env, capture_output=True, text=True, encoding="utf-8", check=True, timeout=30)
            self.assertIn("--piggyback-dir", help_text.stdout)
            for script, args in [("build.sh", ["--cluster", "AE/configs/cluster.example.json", "--dry-run"]),
                                 ("run_e2e.sh", ["--cluster", "AE/configs/cluster.example.json", "--run-id", "outside-shell", "--dry-run"]),
                                 ("run_e2e.sh", ["--platform", "a800", "--build", "--dry-run"]),
                                 ("run_e2e.sh", ["--platform", "l20", "--build", "--dry-run"]),
                                 ("run_piggyback.sh", ["--platform", "a800", "--dry-run"]),
                                 ("run_coding.sh", ["--build", "--dry-run"]),
                                 ("run_piggyback.sh", ["--platform", "l20", "--build", "--dry-run"]),
                                 ("run_scalability.sh", ["--build", "--dry-run"]),
                                 ("run_scalability.sh", ["--cluster", "AE/configs/cluster16.example.json", "--run-id", "outside-scale-shell", "--dry-run"]),
                                 ("run_a800_single.sh", ["--run-id", "outside-a800-shell", "--dry-run"])]:
                result = subprocess.run([str(bash), "--noprofile", "--norc", (common.ROOT/"AE"/script).as_posix(), *args],
                    cwd=tmp, env=env, capture_output=True, text=True, encoding="utf-8", check=True, timeout=30)
                plan = json.loads(result.stdout)
                self.assertFalse(plan["ssh_executed"])
                if script == "run_coding.sh":
                    self.assertEqual((plan["run_id"], plan["physical_nodes"]), ("l20-fig13", 8))
                    self.assertEqual({c["figure"] for c in plan["cases"]}, {"fig13"})
                    self.assertNotIn("--mock-data", plan["example"]["argv"])
                if "--platform" in args:
                    platform = args[args.index("--platform")+1]
                    if platform == "a800":
                        self.assertTrue(plan["config"]["smoke"])
                        for j in plan["jobs"] + plan["training_baselines"]:
                            self.assertEqual(j["argv"].count("--mock-data"), 1)
                            self.assertNotIn("--data-path", j["argv"])
                    if script == "run_piggyback.sh":
                        self.assertEqual(plan["run_id"], platform+"-fig16")
                        self.assertEqual(len(plan["parity_comparison"]), 4 if platform == "a800" else 12)
                        self.assertFalse(plan["gpu_executed"])
                        continue
                    self.assertEqual(plan["run_id"], platform+"-main")
                    self.assertEqual(plan["physical_nodes"], 1 if platform == "a800" else 4)
                    self.assertEqual(sum(not c["unsupported"] for c in plan["cases"]), 19 if platform == "a800" else 49)
                    self.assertFalse(plan["gpu_executed"])
                if script == "run_scalability.sh" and "--build" in args:
                    self.assertEqual(plan["run_id"], "l20-scale")
                    self.assertEqual([s["nodes"] for s in plan["scales"]], [4,8,16])

    def test_report_from_outside_repository_is_csv_only_by_default(self):
        with tempfile.TemporaryDirectory(prefix="ae report cwd ") as tmp:
            out = Path(tmp)/"results with spaces"; out.mkdir()
            self.report_fixture(out)
            subprocess.run([sys.executable, str(common.ROOT/"AE/scripts/report.py"), "--run-dir", str(out)],
                           cwd=tmp, check=True, capture_output=True)
            self.assertTrue((out/"summary.csv").is_file())
            self.assertFalse((out/"figures").exists())


if __name__ == "__main__": unittest.main()
