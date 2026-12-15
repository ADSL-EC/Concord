"""Local A800 reset tests; Linux /proc and flock are exercised without GPUs."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cleanup
import common
import controller


@unittest.skipUnless(sys.platform.startswith("linux"), "Requires Linux process groups and flock")
class CleanupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.repo = self.base/"workers"
        self.results = self.base/"AE/results"
        self.root = self.base/"checkpoints"
        self.shm = self.base/"shm"
        self.shm.mkdir()
        self.machine = dict(platform="A800", simulation=True, execution="local", repository=str(self.repo),
                            checkpoint_root=str(self.root), python=sys.executable, nodes=[dict(id=0)])
        self.lock = self.repo/".ae-cluster-lock.json"
        self.run_id = "a800-main"
        self.group = "2p7b-concord"
        self.checkpoint = self.root/self.run_id/self.group/"generation-abcdef12"
        self.checkpoint.mkdir(parents=True)
        (self.checkpoint/"part").write_bytes(b"test")
        self.run_dir = self.results/self.run_id
        self.manifest = self.run_dir/"manifest.json"
        self.state = dict(schema=2, platform="A800", status="failed", simulation=True, cluster=self.machine,
                          source=dict(digest="b"*64), workloads={self.group: dict(checkpoint=str(self.checkpoint))})
        common.write_json(self.manifest, self.state)
        self.worker = self.repo/("b"*16)/"AE/results"/self.run_id
        self.out = self.worker/"save-case"/"repeat-01-cafebabe"/"save"/"node0"
        self.out.mkdir(parents=True)
        (self.out/"launch.log").write_text("preserve")
        meta = dict(case=dict(id="save-case"), phase="save")
        session = common.digest([self.run_id, "save-case", "save", "cafebabe"])[:24]
        self.limit = self.shm/("ae-nic-"+session)
        self.limit.touch()
        self.jobs = self.run_dir/"raw"/self.group/"save-save-cafebabe/jobs.json"
        common.write_json(self.jobs, {"0": dict(output=str(self.out), checkpoint=str(self.checkpoint),
                           env=dict(NIC_PARTITION_SESSION=session, AE_JOB=json.dumps(meta)))})
        self.figures = self.results/"a800-figures"
        self.figures.mkdir()
        (self.figures/"fig09.png").touch()

    def clean(self, dry_run=False, runs=None):
        with contextlib.redirect_stdout(io.StringIO()):
            cleanup.cleanup(self.machine, runs or [self.run_id], dry_run, self.results, self.shm)

    def test_dry_run_archive_and_repeat(self):
        other = self.results/"a800-fig16"
        other.mkdir()
        unrelated = self.root/"other"
        unrelated.mkdir()
        self.clean(True)
        self.assertTrue(self.manifest.exists() and self.checkpoint.exists() and self.limit.exists())
        self.assertFalse(self.lock.exists())
        self.clean()
        self.clean()
        self.assertTrue(other.exists() and unrelated.exists())
        self.assertFalse(self.run_dir.exists() or self.worker.exists() or self.checkpoint.exists())
        self.assertFalse(self.lock.exists() or self.figures.exists() or self.limit.exists())
        self.assertEqual(len(list(self.results.glob("archive/*/a800-main/manifest.json"))), 1)
        self.assertEqual(len(list(self.results.glob("archive/*/a800-figures/fig09.png"))), 1)
        self.assertEqual(next(self.repo.rglob("launch.log")).read_text(), "preserve")
        self.run_dir.mkdir()  # original ID is reusable

    def test_active_controller_then_stale_lock(self):
        controller.acquire(self.machine, "test-token", self.run_id)
        lock = common.read_json(self.lock)
        self.assertEqual(lock["pid"], os.getpid())
        with self.assertRaises(RuntimeError):
            self.clean()
        self.assertTrue(self.checkpoint.is_dir())
        lock["start_ticks"] = "0"
        common.write_json(self.lock, lock)
        self.clean()
        self.assertFalse(self.lock.exists())

    def test_foreign_lock_and_live_worker(self):
        common.write_json(self.lock, dict(run="other", pid=999999999, start_ticks="0"))
        with self.assertRaises(RuntimeError):
            self.clean()
        self.lock.unlink()
        ticks = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
        common.write_json(self.out/"process.json", dict(pid=os.getpid(), start_ticks=ticks))
        with self.assertRaisesRegex(RuntimeError, "Worker still running"):
            self.clean()
        self.assertFalse(self.lock.exists())
        self.assertTrue(self.manifest.exists() and self.checkpoint.exists())

    def test_unsafe_paths(self):
        with self.assertRaises(ValueError):
            self.clean(runs=["../other"])
        self.state["workloads"][self.group]["checkpoint"] = str(self.root/"other"/self.group/self.checkpoint.name)
        common.write_json(self.manifest, self.state)
        with self.assertRaises(ValueError):
            self.clean()
        self.assertTrue(self.manifest.exists() and self.checkpoint.exists())

    def test_symlink_redirect(self):
        target = self.base/"other"
        self.checkpoint.rename(target)
        self.checkpoint.symlink_to(target, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.clean()
        self.assertTrue((target/"part").is_file())

    def test_validate_both_before_modifying_either(self):
        common.write_json(self.results/"a800-fig16/manifest.json", dict(self.state, platform="L20"))
        with self.assertRaises(ValueError):
            self.clean(runs=cleanup.DEFAULT_RUNS)
        self.assertTrue(self.manifest.exists() and self.checkpoint.exists())

    def fixture_cli(self):
        for name in ("cleanup.sh", "scripts/cleanup.py", "scripts/cleanup_worker.py", "scripts/common.py",
                     "scripts/controller.py", "scripts/node.py", "scripts/timing.py"):
            target = self.base/"AE"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(common.ROOT/"AE"/name, target)
        inventory = self.base/"machine.json"
        common.write_json(inventory, self.machine)
        return ["bash", str(self.base/"AE/cleanup.sh"), "--cluster", str(inventory)]

    def test_cli_from_another_directory(self):
        result = subprocess.run(self.fixture_cli()+["--all", "--dry-run"], cwd=self.repo,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DRY_RUN", result.stdout)
        self.assertIn(str(self.checkpoint), result.stdout)
        self.assertTrue(self.manifest.is_file())

    def spawn(self, argv, **kw):
        p = subprocess.Popen(argv, start_new_session=True, **kw)
        def reap():
            if p.poll() is None:
                p.kill()
            p.wait(timeout=5)
        self.addCleanup(reap)
        return p

    def test_one_command_stops_controller_and_worker(self):
        cmd = self.fixture_cli()+["--all"]
        script = self.base/"AE/scripts/e2e.py"
        # Use the actual controller lock, execution, signal handling and stop
        # path, replacing only GPU training with a sleeping Python process.
        script.write_text("""
import json, signal, sys
from pathlib import Path
import controller, common
m = Path(sys.argv[1])
state = common.read_json(m)
cluster = state['cluster']
token = 'one-command-test'
controller.acquire(cluster, token, m.parent.name)
try:
    state.update(status='running', lock_token=token)
    common.write_json(m, state)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    job = common.read_json(Path(sys.argv[2]))
    controller.execute_phase(cluster, {'0': job}, Path(sys.argv[3]))
except KeyboardInterrupt:
    state['status'] = 'interrupted'
    common.write_json(m, state)
finally:
    controller.release(cluster, token)
""")
        out = self.worker/"train"/"repeat-01-ff001122"/"train"/"node0"
        repo = self.repo/("b"*16)
        common.write_json(repo/".ae-source.json", dict(files={}, digest="b"*64))
        job = self.base/"job.json"
        common.write_json(job, dict(output=str(out), repository=str(repo), source_digest="b"*64,
                                    env={"AE_JOB":json.dumps(dict(output=str(out)))}, timeout=20,
                                    argv=[sys.executable, "-c", "import time; time.sleep(20)"]))
        other = self.spawn(["sleep", "30"])
        launcher = self.spawn([sys.executable, str(script), str(self.manifest), str(job),
                               str(self.run_dir/"raw/train/train-train-ff001122")])
        deadline = time.monotonic()+6
        while not (out/"process.json").exists() and time.monotonic() < deadline:
            self.assertIsNone(launcher.poll())
            time.sleep(.05)
        worker = common.read_json(out/"process.json")
        preview = subprocess.run(cmd+["--dry-run"], text=True, capture_output=True, timeout=8)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("Stop controller", preview.stdout)
        self.assertTrue(cleanup.alive(worker) and self.lock.exists())
        self.assertIsNone(launcher.poll())
        result = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(launcher.wait(timeout=3), 0)
        self.assertFalse(cleanup.alive(worker))
        self.assertIsNone(other.poll())
        self.assertFalse(self.lock.exists() or self.run_dir.exists() or self.checkpoint.exists())
        archived = next(self.results.glob("archive/*/a800-main/manifest.json"))
        self.assertEqual(common.read_json(archived)["status"], "interrupted")

    def test_worker_without_controller(self):
        with (self.out/"launch.log").open("ab") as log:
            env = dict(os.environ, AE_JOB=json.dumps(dict(output=str(self.out))))
            p = self.spawn(["sleep","30"], env=env, stdout=log)
            common.write_json(self.out/"process.json", cleanup.process_stat(p.pid))
            self.clean(True)
            self.assertIsNone(p.poll())
            self.clean()
            self.assertIsNotNone(p.poll())
            self.assertFalse(self.run_dir.exists())

    def test_stubborn_orphan_in_its_own_session(self):
        ready = self.base/"ready"
        # torchrun has exited but a rank still has the launch log open.
        common.write_json(self.out/"process.json", dict(pid=999999999, start_ticks="1"))
        with (self.out/"launch.log").open("ab") as log:
            code = ("import signal, sys, time, pathlib; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "pathlib.Path(sys.argv[1]).touch(); time.sleep(30)")
            p = self.spawn([sys.executable, "-c", code, str(ready)], stdout=log,
                           env=dict(os.environ, AE_JOB=json.dumps(dict(output=str(self.out)))))
            deadline = time.monotonic()+3
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue(ready.exists())
            self.clean()
            self.assertEqual(p.poll(), -9)
            self.assertFalse(self.run_dir.exists())

    def test_unrelated_live_process_is_never_signalled(self):
        p = self.spawn(["sleep","30"])
        common.write_json(self.out/"process.json", cleanup.process_stat(p.pid))
        with self.assertRaisesRegex(RuntimeError, "ownership mismatch"):
            self.clean()
        self.assertIsNone(p.poll())
        self.assertTrue(self.manifest.is_file() and self.checkpoint.exists())


if __name__ == "__main__":
    unittest.main()
