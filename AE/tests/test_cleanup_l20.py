"""Exercise the SSH protocol in isolated directories without networking or CUDA."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import common
import controller
from cleanup_worker import process_stat


@unittest.skipUnless(sys.platform.startswith("linux"), "Uses /proc and isolated SSH executables")
class L20Cleanup(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.ae = self.base/"AE"
        self.results = self.ae/"results"
        for name in ("cleanup.sh", "scripts/cleanup.py", "scripts/cleanup_worker.py", "scripts/cleanup_l20.py",
                     "scripts/common.py", "scripts/controller.py", "scripts/timing.py"):
            path = self.ae/name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(common.ROOT/"AE"/name, path)
        # No real SSH binary in PATH. Translate each worker's two virtual
        # filesystem roots and run the actual standalone Python payload.
        ssh = self.base/"ssh"
        ssh.write_text("#!" + sys.executable + r"""
import base64, json, os, shlex, sys
from pathlib import Path
base = Path(__file__).parent/sys.argv[-2]
argv = shlex.split(sys.argv[-1])
data = json.loads(base64.b64decode(argv[-1]))
if (base/("fail-"+data["phase"])).exists():
    sys.exit("simulated disconnect")
assert data["root"] == "/worker"
data["root"] = str(base/"worker")
for run in data["runs"]:
    assert run["checkpoint_root"] == "/shm"
    run["checkpoint_root"] = str(base/"shm")
argv[-1] = base64.b64encode(json.dumps(data).encode()).decode()
os.execv(argv[0], argv)
""")
        ssh.chmod(0o700)
        (self.base/"dirname").symlink_to(shutil.which("dirname"))
        self.inventory = dict(platform="L20", repository="/worker", checkpoint_root="/shm", python=sys.executable,
                              nodes=[dict(id=i, ssh_host=f"node{i}") for i in range(16)])
        for i in range(16):
            (self.base/f"node{i}/worker").mkdir(parents=True)
        common.write_json(self.ae/"configs/cluster.local.json", self.cluster(4))
        common.write_json(self.ae/"configs/cluster16.local.json", self.inventory)
        self.main = "l20-main"
        self.make_run(self.main)
        self.lock = self.base/"node0/worker/.ae-cluster-lock.json"

    def cluster(self, n):
        return dict(self.inventory, nodes=self.inventory["nodes"][:n])

    def output(self, i, name):
        return self.base/f"node{i}/worker"/("b"*16)/"AE/results"/name/"save/attempt/save"/f"node{i}"

    def checkpoint(self, i, name, leaf="generation-abc12345"):
        return self.base/f"node{i}/shm"/name/"10b-concord"/leaf

    def make_run(self, name, count=4):
        state = dict(platform="L20", source=dict(digest="b"*64), cluster=self.cluster(count),
                     status="failed", lock_token=name+"-token",
                     workloads={"10b-concord": dict(checkpoint=f"/shm/{name}/10b-concord/generation-abc12345")})
        common.write_json(self.results/name/"manifest.json", state)
        for i in range(count):
            out = self.output(i, name)
            out.mkdir(parents=True)
            (out/"launch.log").write_text("log")
            self.checkpoint(i, name).mkdir(parents=True)

    def clean(self, *args, fails=False):
        result = subprocess.run([shutil.which("bash"), str(self.ae/"cleanup.sh"), "--platform", "l20", *args],
                                env=dict(os.environ, PATH=str(self.base), AE_PYTHON=sys.executable),
                                cwd=self.base/"node0", capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, int(fails), result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_preflight_retry_and_earlier_generation(self):
        old = self.checkpoint(0, self.main, "generation-abc12344")
        old.mkdir()
        keep = self.checkpoint(0, self.main, "generation-abc12346")
        keep.mkdir()
        common.write_json(self.results/self.main/"raw/10b-concord/save-save-abc12344/jobs.json",
                          {"0": dict(output="/worker/"+"b"*16+"/AE/results/l20-main/a",
                                     checkpoint="/shm/l20-main/10b-concord/"+old.name)})
        failure = self.base/"node3/fail-preview"
        failure.touch()
        self.assertIn("disconnect", self.clean("--all", fails=True))
        self.assertTrue(old.exists() and self.output(2, self.main).is_dir())
        failure.unlink()
        failure = self.base/"node3/fail-archive"
        failure.touch()
        self.clean("--all", fails=True)
        self.assertTrue((self.results/self.main/"manifest.json").exists())
        self.assertFalse(self.output(2, self.main).exists())
        failure.unlink()
        self.clean("--all")
        self.assertTrue(keep.exists())
        self.assertFalse(old.exists() or self.checkpoint(3, self.main).exists())
        self.assertIn("No results", self.clean("--all"))

    def test_foreign_lock_missing_identity_inventory_and_symlink(self):
        common.write_json(self.lock, dict(token="other", run=self.main))
        self.assertIn("another or unverified", self.clean("--all", fails=True))
        common.write_json(self.lock, dict(token=self.main+"-token", run=self.main))
        self.assertIn("Cannot verify controller", self.clean("--all", fails=True))
        self.lock.unlink()
        path = self.checkpoint(1, self.main)
        path.rmdir()
        path.symlink_to(self.base)
        self.assertIn("symlink", self.clean("--all", fails=True))
        manifest = self.results/self.main/"manifest.json"
        state = common.read_json(manifest)
        state["cluster"]["nodes"][0]["ssh_host"] = "untrusted"
        common.write_json(manifest, state)
        self.assertIn("Inventory mismatch", self.clean("--all", fails=True))
        self.assertTrue(self.checkpoint(0, self.main).exists())

    def test_all_scale_prefixes_and_shared_workers(self):
        self.make_run("l20-fig16")
        (self.results/"l20-figures").mkdir()
        parent = self.results/"l20-scale"
        children = []
        for n in (4, 8, 16):
            name = f"l20-scale-n{n}"
            children.append(dict(nodes=n, run_id=name))
            self.make_run(name, n)
            common.write_json(parent/f"resolved/cluster-n{n}.json", self.cluster(n))
        common.write_json(parent/"manifest.json", dict(kind="scalability", platform="L20", status="completed",
                          source=dict(digest="b"*64), children=children))
        self.assertIn("parent", self.clean("--run-id", "l20-scale-n4", fails=True))
        extra = self.checkpoint(7, "l20-scale-n4")
        extra.mkdir(parents=True)
        self.clean("--all")
        self.assertTrue(extra.exists())
        archive, = (self.results/"archive").iterdir()
        self.assertEqual(len(list(archive.iterdir())), 7)
        for n in (4, 8, 16):
            self.assertFalse(self.checkpoint(n-1, f"l20-scale-n{n}").exists())
        self.assertTrue(list((self.base/"node15/worker").rglob("archive/*/l20-scale-n16/*/*/*/*/launch.log")))

    def test_interrupted_parent_unlocks_unstarted_nodes(self):
        parent = self.results/"l20-scale"
        self.make_run("l20-scale-n4")
        children = []
        for n in (4, 8, 16):
            children.append(dict(nodes=n, run_id=f"l20-scale-n{n}", status="completed" if n == 4 else "pending"))
            common.write_json(parent/f"resolved/cluster-n{n}.json", self.cluster(n))
        record = dict(controller.controller_host(), pid=os.getpid(), start_ticks="0")
        common.write_json(parent/"manifest.json", dict(kind="scalability", platform="L20", status="running",
                          source=dict(digest="b"*64), children=children, controller=record, lock_token="scale"))
        locks = [self.base/f"node{i}/worker/.ae-cluster-lock.json" for i in range(16)]
        for lock in locks:
            common.write_json(lock, dict(run="l20-scale", token="scale"))
        self.clean("--run-id", "l20-scale")
        self.assertFalse(any(lock.exists() for lock in locks))
        self.assertTrue(self.checkpoint(0, self.main).exists())
        self.assertFalse(parent.exists() or self.checkpoint(3, "l20-scale-n4").exists())

    def spawn(self, args, **kw):
        process = subprocess.Popen(args, start_new_session=True, **kw)
        def reap():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        self.addCleanup(reap)
        return process

    def test_active_controller_and_orphan_worker(self):
        script = self.ae/"scripts/e2e.py"
        script.write_text("""
import sys, time, common, controller
from pathlib import Path
directory = Path(sys.argv[1])
state = common.read_json(directory/"manifest.json")
controller.mark_running(directory, state, state["lock_token"])
time.sleep(120)
""")
        path = self.results/self.main
        common.write_json(self.lock, dict(token=self.main+"-token", run=self.main))
        parent = self.spawn([sys.executable, str(script), str(path)])
        for _ in range(100):
            if "controller" in common.read_json(path/"manifest.json"):
                break
            time.sleep(.03)
        out = self.output(1, self.main)
        sleep = [sys.executable, "-c", "import time; time.sleep(120)"]
        worker = self.spawn(sleep, env=dict(os.environ, AE_JOB=json.dumps(dict(output=str(out)))))
        other = self.spawn(sleep)
        common.write_json(out/"process.json", process_stat(worker.pid))
        self.assertIn("Stop controller", self.clean("--all", "--dry-run"))
        self.assertTrue(parent.poll() is None and worker.poll() is None and self.lock.exists())
        self.clean("--run-id", self.main)
        self.assertIsNotNone(parent.wait(timeout=2))
        self.assertIsNotNone(worker.wait(timeout=2))
        self.assertIsNone(other.poll())
        self.assertFalse(self.lock.exists() or path.exists() or self.checkpoint(1, self.main).exists())
