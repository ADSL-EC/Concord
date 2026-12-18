"""No cloud, SSH, compiler, or GPU access."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import coding
import common
import controller
import l20
import l20_worker
import scalability


class HostBuildTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.hosts = self.root / "AE/hosts.txt"
        self.hosts.parent.mkdir()
        self.hosts.write_text("# deployment\n" + "".join(f"n{i} # worker\n" for i in range(11)))
        for name in ("cluster16", "scalability"):
            path = Path(f"AE/configs/{name}.example.json")
            common.write_json(self.root / path, common.read_json(common.ROOT / path))
        self.template = common.read_json(self.root / "AE/configs/cluster16.example.json")
        for module in (l20, common, controller, scalability):
            stack.enter_context(patch.object(module, "ROOT", self.root))
        self.log = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(controller, "snapshot", return_value=({"digest": "abc"}, b"source")))
        self.remote = stack.enter_context(patch.object(controller, "remote", side_effect=self.worker))

    def worker(self, cluster, target, action, stdin=None):
        i = target["id"]
        if action["action"] == "probe":
            if i in (1, 6):
                return {"offline": "timed out"}
            node = dict(self.template["nodes"][i], control_ip=f"10.1.0.{i+1}",
                        checkpoint_ips=[f"10.1.0.{i+1}"]*4 + [f"10.2.0.{i+1}"]*4)
            return dict(node=node, interface="eth0", boot=str(i), missing=[])
        if action["action"] == "prepare":
            return dict(environment={"data_files": {}}, modules={})
        if action["action"] == "indices":
            return {"fixture": "digest"}
        if action["action"] in ("lock", "fetch"):
            return {}
        raise AssertionError(action)

    def test_shared_build_and_noncontiguous_hosts(self):
        path = l20.build(self.hosts)
        built = common.read_json(path)
        self.assertEqual(built["discovery"]["scales"], [4, 8])
        self.assertEqual(built["discovery"]["unused"], ["n10"])
        self.assertEqual(built["indices"]["spec"]["counts"], [32, 144, 256])
        self.assertEqual(sum(c.args[2]["action"] == "prepare" for c in self.remote.call_args_list), 8)
        self.assertEqual(sum(c.args[2]["action"] == "indices" for c in self.remote.call_args_list), 8)
        common.write_json(self.root / "AE/build/latest.json", {"manifest": "unrelated-a800-build"})
        self.remote.reset_mock()
        args = coding.parse_args([])
        cluster, config = coding.resolve(args)
        self.assertEqual(args.build_manifest, str(path))
        self.assertEqual(cluster, common.read_json(common.inventory_path(None, "cluster16", False)))
        self.assertEqual([n["ssh_host"] for n in cluster["nodes"]], ["n0","n2","n3","n4","n5","n7","n8","n9"])
        self.assertEqual(l20.index_spec(cluster, config), built["indices"]["spec"])
        self.assertEqual([n["id"] for n in cluster["nodes"]], list(range(8)))
        self.log.seek(0)
        self.log.truncate()
        with patch.object(sys, "argv", ["scalability.py", "--dry-run"]):
            scalability.main()
        plan = json.loads(self.log.getvalue())
        self.assertEqual([s["nodes"] for s in plan["scales"]], [4, 8])
        self.assertEqual(plan["scales"][1]["example"]["env"]["CONCORD_RANK_IP_63"], "10.2.0.10")
        self.remote.assert_not_called()
        self.hosts.write_text("a\nb\nc\nd\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            coding.resolve(coding.parse_args([]))

    def test_failed_cache_does_not_publish(self):
        def bad(*args, **kwargs):
            if args[2]["action"] == "indices" and args[1]["id"] == 7:
                return {"fixture": "different"}
            return self.worker(*args, **kwargs)
        self.remote.side_effect = bad
        with self.assertRaisesRegex(RuntimeError, "indices differ"):
            l20.build(self.hosts)
        self.assertFalse((self.root / "AE/build/l20.json").exists())
        self.assertEqual(sum(bool(c.args[2].get("release")) for c in self.remote.call_args_list), 8)

    def test_four_only_and_duplicate_host(self):
        self.hosts.write_text("n0\nn1\nn2\nn3\nn4\n")
        built = common.read_json(l20.build(self.hosts))
        self.assertEqual(built["discovery"]["scales"], [4])
        with self.assertRaisesRegex(ValueError, "Requested 8"):
            coding.resolve(coding.parse_args([]))
        self.remote.side_effect = lambda c, n, a, data: self.worker(c, dict(n, id=0), a)
        with self.assertRaisesRegex(ValueError, "Duplicate machine"):
            l20.build(self.hosts)

    def test_dry_run_and_invalid_targets(self):
        l20.build(self.hosts, dry_run=True)
        self.assertFalse(json.loads(self.log.getvalue())["ssh_executed"])
        for bad in ("n0", "-o", "a b", "a;cmd"):
            self.hosts.write_text(f"n0\nn1\nn2\n{bad}\n")
            with self.assertRaises(ValueError):
                l20.build(self.hosts)
        self.remote.assert_not_called()

    def test_build_cli_from_outside_repository(self):
        result = subprocess.run([sys.executable, "-B", str(ORIGINAL_ROOT / "AE/scripts/controller.py"),
                                 "build", "--hosts", str(self.hosts), "--dry-run"],
                                cwd=self.root, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["hosts"], [f"n{i}" for i in range(11)])
        self.assertFalse((self.root / "AE/build").exists())

    def test_data_only_sent_to_missing_workers_and_never_replaced(self):
        source = self.root / "tiny.idx"
        source.write_bytes(b"fixture")
        cluster = dict(self.template, nodes=self.template["nodes"][:2])
        self.remote.side_effect = None
        l20.sync_data(cluster, {0: [], 1: [str(source)]}, [str(source)])
        self.remote.assert_called_once()
        _, worker, action, content = self.remote.call_args.args
        self.assertEqual((worker["id"], content), (1, b"fixture"))
        self.assertEqual(action["sha256"], hashlib.sha256(content).hexdigest())
        dest = self.root / "worker/tiny.idx"
        action["path"] = str(dest)
        with patch.object(sys, "stdin") as stream:
            stream.buffer.read.return_value = content
            l20_worker.install_data(action)
            self.assertEqual(dest.read_bytes(), content)
            dest.write_bytes(b"existing")
            with self.assertRaisesRegex(RuntimeError, "overwrite"):
                l20_worker.install_data(action)
        self.assertEqual(dest.read_bytes(), b"existing")

    def test_rdma_and_smt_placement(self):
        for i in (0, 1):
            port = self.root / f"erdma_{i}/ports/1"
            (port / "gids").mkdir(parents=True)
            (port / "state").write_text("4: ACTIVE")
            (port / "gids/1").write_text(f"::ffff:10.0.0.{i+1}")
        self.assertEqual(l20_worker.links("10.0.0.2", self.root),
                         (["erdma_1","erdma_0"], ["10.0.0.2","10.0.0.1"]))
        with self.assertRaisesRegex(RuntimeError, "control address"):
            l20_worker.links("10.0.0.8", self.root)
        for i in range(128):
            folder = self.root / f"cpu{i}/topology"
            folder.mkdir(parents=True)
            (folder / "thread_siblings_list").write_text(f"{i%64},{i%64+64}")
        self.assertEqual(l20_worker.cpu_sets(range(128), self.root),
                         self.template["nodes"][0]["cpu_sets_by_local_rank"])

    def test_only_connectivity_failures_skipped(self):
        with patch.object(controller, "remote", new=ORIGINAL_REMOTE), patch.object(
                controller, "ROOT", ORIGINAL_ROOT), patch.object(subprocess, "run") as run:
            for message, offline in [(b"Connection timed out", True), (b"Host key verification failed", False),
                                     (b"Permission denied", False)]:
                run.return_value = subprocess.CompletedProcess([], 255, stderr=message)
                args = self.template, self.template["nodes"][0], dict(action="probe")
                if offline:
                    self.assertIn("offline", controller.remote(*args))
                else:
                    with self.assertRaises(RuntimeError):
                        controller.remote(*args)


ORIGINAL_REMOTE = controller.remote
ORIGINAL_ROOT = common.ROOT
