"""CPU-only checks of Gemini's real recovery functions, without CUDA/RDMA imports."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[2]


class GeminiBufferLayoutTests(unittest.TestCase):
    def setUp(self):
        self.ns = dict(logger=Mock(), _hw_assignments={}, _hw_preloaded={},
                       _hw_recv_bufs={}, _recovery_meta={}, _replica_needed={},
                       _replica_preloaded={}, _replica_failed_sources={},
                       _replica_recv_bufs={}, _replica_tensor_sizes={},
                       _replica_sizes={}, _replica_healthy=set())
        functions = []
        for file, names in [
            ("megatron/core/dist_checkpointing/strategies/state_dict_decomposer.py",
             {"tensor_layout_size"}),
            ("megatron/training/gemini_replicas_legacy.py",
             {"_recovery_prealloc_buffers", "_hw_recovery_transfer", "_replica_recovery_preload"}),
        ]:
            tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
            functions.extend(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names)
        module = ast.Module(body=[ast.ImportFrom(module="__future__",
                            names=[ast.alias(name="annotations")], level=0)] + functions,
                            type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), "real_gemini_recovery", "exec"), self.ns)

    def check_main_receive(self, infos, expected):
        buf = SimpleNamespace(numel=lambda: expected)
        manager = SimpleNamespace(gemini_replicas_pin_memory=False, use_rdma=False,
                                  get_recovery_buffer=Mock(return_value=buf),
                                  recv_from_rank=Mock(return_value=buf))
        self.ns["_hw_assignments"][0] = dict(is_sender=False, sender=1, combined_size=expected+1024)
        self.ns["_recovery_meta"][0] = dict(tensor_infos=infos)
        self.ns["_recovery_prealloc_buffers"](manager, 0, {0}, set(), reuse_workspace=True)
        manager.get_recovery_buffer.assert_called_once_with(("main_recv", 0), expected,
                                                           prefer_torch_pinned=True)
        self.assertIs(self.ns["_hw_recovery_transfer"](manager, 0), buf)
        manager.recv_from_rank.assert_called_once_with(1, expected, buffer=buf)

    def test_aligned_layout_includes_gaps(self):
        self.check_main_receive([SimpleNamespace(offset=0, size_bytes=100),
                                 SimpleNamespace(offset=128, size_bytes=100)], 228)

    def test_tightly_packed_legacy_checkpoint_remains_supported(self):
        self.check_main_receive([SimpleNamespace(offset=0, size_bytes=100),
                                 SimpleNamespace(offset=100, size_bytes=100)], 200)

    def test_empty_extra_state_preserves_aligned_span(self):
        self.check_main_receive([SimpleNamespace(offset=0, size_bytes=4),
                                 SimpleNamespace(offset=64, size_bytes=0)], 64)

    def test_replica_rebuild_uses_same_layout_size(self):
        infos = [SimpleNamespace(offset=0, size_bytes=100),
                 SimpleNamespace(offset=128, size_bytes=100)]
        self.ns["_replica_needed"] = {2: 1}
        self.ns["_replica_failed_sources"] = {0: [2]}
        self.ns["_replica_healthy"] = {1}
        def gather(target, local):
            target[:] = [{}, {2: dict(tensor_infos=infos, tensor_buffer_size=228)}, {}]
        self.ns["torch"] = SimpleNamespace(distributed=SimpleNamespace(all_gather_object=gather))
        self.ns["_replica_recovery_preload"](Path("/unused"), 0, 3)
        self.assertEqual(self.ns["_replica_tensor_sizes"][2], 228)


if __name__ == "__main__":
    unittest.main()
