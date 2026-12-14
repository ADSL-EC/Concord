"""No-GPU regression tests for core windows and legacy log-to-CSV replay."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report
from timing import bulk_recovery_metrics, replay_record, save_metrics


class CoreTimingTests(unittest.TestCase):
    def test_result_persistence_before_native_exit_can_be_overwritten_by_failure(self):
        from entry import Observer
        with tempfile.TemporaryDirectory() as temporary:
            observer=Observer.__new__(Observer)
            observer.path=Path(temporary);observer.rank=0
            observer.job=dict(expected_world=4,case=dict(id="hw"),phase="measure",failed_ranks=[0],smoke=True)
            observer.samples=[dict(repeat=i,metrics=dict(recovery_s=.7)) for i in range(1,6)]
            observer.write_result()
            path=observer.path/"result-rank-0000.json"
            self.assertEqual(json.loads(path.read_text())["status"],"completed")
            observer.write_result(RuntimeError("finalization failed"))
            self.assertEqual(json.loads(path.read_text())["status"],"failed")

    def test_save_excludes_outer_setup_and_preserves_pipeline_overlap(self):
        values = save_metrics(dict(save_e2e_s=3., save_ready_s=103., iteration_with_save_s=110.,
                                   save_d2h_s=2., save_net_s=2., save_encode_s=2.))
        self.assertEqual(values["save_ready_s"], 3.)
        self.assertEqual(values["iteration_with_save_s"], 10.)

    def test_recovery_ignores_setup_read_allocation_and_barriers(self):
        values = bulk_recovery_metrics(dict(network_encode=2., rebuild_sd=.1, net_s=1.5,
                                           decode_s=1.5, prep_copy=100., alloc=100., barrier=100.), .4)
        self.assertEqual(values["recovery_s"], 2.5)

    def test_missing_core_timing_is_never_replaced_by_outer_timer(self):
        with self.assertRaises(KeyError): save_metrics(dict(save_ready_s=103., iteration_with_save_s=110.))
        with self.assertRaises(KeyError): bulk_recovery_metrics(dict(prep_copy=100.), .4)

    def test_replication_transfer_is_network_with_no_decode(self):
        values = bulk_recovery_metrics(dict(network_encode=2., rebuild_sd=.1), .4, replication=True)
        self.assertEqual(values["recovery_net_s"], 2.)
        self.assertEqual(values["recovery_decode_s"], 0.)
        self.assertEqual(values["recovery_s"], 2.5)

    def test_layerwise_recovery_keeps_native_completion_not_sum_of_stages(self):
        record = dict(affected=True, samples=[dict(repeat=1, metrics=dict(
            recovery_s=3., recovery_h2d_s=2., recovery_net_s=2., recovery_decode_s=2., next_iteration_s=4.))])
        result = replay_record(dict(scheme="concord", operation="hw1"), record, [])
        self.assertEqual(result["samples"][0]["metrics"]["recovery_s"], 3.)

    def test_csv_replays_rank_local_windows_and_exports_no_setup_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = dict(id="recovery-10b-gemini2-sw", experiment="recovery", figure="fig10", model="10b",
                        scheme="gemini2", operation="sw", status="completed", repeats=[])
            for index in range(1, 6):
                case["repeats"].append(dict(repeat=index, attempt="old", status="completed",
                    directory="/different/controller/raw/10b-gemini2/measure-sw-old",
                    metrics=dict(recovery_s=103., next_iteration_s=4., prep_copy_s=100.)))
            for rank, network, h2d in [(0, 2., .4), (1, .5, .2)]:
                node = root / "raw/10b-gemini2/measure-sw-old" / f"node{rank}"
                node.mkdir(parents=True)
                record = dict(schema=2, rank=rank, world=2, phase="measure", affected=True,
                              status="completed", case=case["id"], samples=[])
                events = []
                for index in range(1, 6):
                    record["samples"].append(dict(repeat=index, metrics=dict(recovery_s=103.+rank, next_iteration_s=4.)))
                    events.append(dict(event="restore_subwindows", sample=index, h2d_s=h2d,
                        native_timings=dict(network_encode=network, rebuild_sd=.1, prep_copy=100., barrier=100.)))
                (node/f"result-rank-{rank:04d}.json").write_text(json.dumps(record))
                (node/f"events-rank-{rank:04d}.jsonl").write_text("\n".join(map(json.dumps, events)))
            manifest = dict(config=dict(sampling=dict(measured_repeats=5), parallelism=dict(nodes=2, gpus_per_node=1)),
                            cases=[case], status="completed")
            (root/"manifest.json").write_text(json.dumps(manifest))
            rows = report.report(root)
            recovery = next(row for row in rows if row["metric"]=="recovery_s")
            self.assertEqual(recovery["mean_s"], 2.5)
            with (root/"samples.csv").open() as stream: samples = list(csv.DictReader(stream))
            self.assertFalse(any("prep" in row["metric"] or "barrier" in row["metric"] for row in samples))
            # Replay changes CSV only; original raw timings remain available.
            self.assertEqual(json.loads((root/"manifest.json").read_text())["cases"][0]["repeats"][0]["metrics"]["recovery_s"], 103.)

    def test_missing_legacy_events_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            case = dict(id="old", repeats=[dict(status="completed", metrics={}, directory="/gone")])
            manifest = dict(config=dict(parallelism=dict(nodes=1, gpus_per_node=1)))
            with self.assertRaisesRegex(ValueError, "Missing raw native"):
                report.core_repeats(Path(root), case, manifest)

    def test_zero_exit_layerwise_events_require_every_rank_and_milestone(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = dict(id="hw", model="10b", scheme="concord", operation="hw1", status="failed", repeats=[])
            manifest = dict(config=dict(sampling=dict(measured_repeats=5), parallelism=dict(nodes=1, gpus_per_node=2)))
            raw = root/"raw/10b-concord/measure-hw1-test"
            node = raw/"node0"; node.mkdir(parents=True)
            meta = dict(case=dict(id="hw"), phase="measure", expected_world=2, failed_ranks=[0])
            (raw/"jobs.json").write_text(json.dumps({"0":dict(env=dict(AE_JOB=json.dumps(meta)))}))
            (node/"exit.json").write_text(json.dumps(dict(exit_code=0)))
            for rank in range(2):
                events = []
                for index in range(1,6):
                    if rank==0: events.append(dict(event="native_recovery_summary", rank=rank, sample=index,
                        name="concord_model_h2d", values=dict(model_h2d_timed_layers=10, model_h2d_total_layers=10,
                                                             model_h2d_done_s=.7)))
                    events.append(dict(event="recovery_sample", rank=rank, repeat=index,
                                       metrics=dict(recovery_s=.7, next_iteration_s=2.)))
                (node/f"events-rank-{rank:04d}.jsonl").write_text("\n".join(map(json.dumps, events)))
            restored = report.finished_layerwise_case(root, case, manifest)
            self.assertEqual(restored["status"], "completed")
            self.assertEqual(len(restored["repeats"]), 5)
            self.assertEqual(case["status"], "failed")  # Original evidence is preserved.
            manifest["cluster"] = dict(nic_limiter=dict(enabled=True, gbps=80))
            self.assertEqual(report.finished_layerwise_case(root, case, manifest)["status"], "failed")
            for rank in range(2):
                (node/f"nic-limit-rank-{rank}.json").write_text(json.dumps(dict(rank=rank,gbps=80,limited_bytes=1024,unknown_peers=0)))
            self.assertEqual(report.finished_layerwise_case(root, case, manifest)["status"], "completed")
            (node/'nic-limit-rank-1.json').write_text(json.dumps(dict(rank=1,gbps=80,limited_bytes=1024,unknown_peers=1)))
            self.assertEqual(report.finished_layerwise_case(root, case, manifest)["status"], "failed")
            manifest.pop("cluster")
            (node/"exit.json").write_text(json.dumps(dict(exit_code=1)))
            self.assertEqual(report.finished_layerwise_case(root, case, manifest)["status"], "failed")
            (node/"exit.json").write_text(json.dumps(dict(exit_code=0)))
            (node/"events-rank-0001.jsonl").unlink()
            self.assertEqual(report.finished_layerwise_case(root, case, manifest)["status"], "failed")

    def test_explicit_limiter_flush_requires_persisted_file(self):
        from entry import flush_nic_limiter_stats
        with tempfile.TemporaryDirectory() as temporary:
            callback=Mock(return_value=0)
            with patch.dict('os.environ',dict(NIC_PARTITION_SESSION='test',NIC_PARTITION_STATS_DIR=temporary,RANK='0')), \
                 patch('ctypes.CDLL',return_value=Mock(nic_partition_flush_stats=callback)):
                with self.assertRaisesRegex(RuntimeError,'missing after explicit flush'):flush_nic_limiter_stats()
                (Path(temporary)/'nic-limit-rank-0.json').write_text('{}')
                self.assertTrue(flush_nic_limiter_stats())
                callback.return_value=-1
                with self.assertRaisesRegex(RuntimeError,'flush failed'):flush_nic_limiter_stats()


if __name__ == "__main__": unittest.main()
