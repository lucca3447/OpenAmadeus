import os
import unittest
from unittest.mock import patch

from app.core.execution_policy import (
    WorkloadClass,
    build_ort_session_config,
    detect_physical_cores,
    resolve_execution_budget,
)


class _FakeSessionOptions:
    def __init__(self) -> None:
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.log_severity_level = 0
        self.graph_optimization_level = None
        self.config_entries = {}

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.config_entries[key] = value


class _FakeGraphOpt:
    ORT_ENABLE_ALL = "ORT_ENABLE_ALL"


class _FakeOrt:
    SessionOptions = _FakeSessionOptions
    GraphOptimizationLevel = _FakeGraphOpt

    @staticmethod
    def get_available_providers():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]


class TestExecutionPolicy(unittest.TestCase):
    def test_cpu_provider_and_zero_spin_wait_enforced(self):
        providers, so = build_ort_session_config(
            WorkloadClass.EMBEDDINGS,
            physical_cores=8,
            ort_module=_FakeOrt,
        )
        self.assertEqual(providers, ["CPUExecutionProvider"])
        self.assertEqual(so.inter_op_num_threads, 1)
        self.assertEqual(so.intra_op_num_threads, 2)
        self.assertEqual(so.config_entries["session.intra_op.allow_spinning"], "0")
        self.assertEqual(so.config_entries["session.inter_op.allow_spinning"], "0")

    def test_stt_burst_leaves_headroom_for_avatar_and_caps_at_7(self):
        b6 = resolve_execution_budget(WorkloadClass.STT_BURST, physical_cores=6)
        b8 = resolve_execution_budget(WorkloadClass.STT_BURST, physical_cores=8)
        b16 = resolve_execution_budget(WorkloadClass.STT_BURST, physical_cores=16)
        self.assertEqual(b6.intra_op_threads, 4)
        self.assertEqual(b8.intra_op_threads, 6)
        self.assertEqual(b16.intra_op_threads, 7)
        self.assertEqual(b16.inter_op_threads, 1)
        self.assertFalse(b16.allow_spinning)

    def test_wake_word_is_single_threaded(self):
        b = resolve_execution_budget(WorkloadClass.WAKE_WORD, physical_cores=12)
        self.assertEqual(b.intra_op_threads, 1)
        self.assertEqual(b.inter_op_threads, 1)

    def test_face_3d_bounded_threads_and_no_spinning(self):
        b = resolve_execution_budget(WorkloadClass.FACE_3D, physical_cores=16)
        self.assertLessEqual(b.intra_op_threads, 2)
        self.assertEqual(b.inter_op_threads, 1)
        self.assertFalse(b.allow_spinning)
        self.assertEqual(b.providers, ("CPUExecutionProvider",))

    def test_graph_opt_all_and_string_workload(self):
        providers, so = build_ort_session_config(
            "depth_map",
            physical_cores=8,
            graph_opt_all=True,
            ort_module=_FakeOrt,
        )
        self.assertEqual(providers, ["CPUExecutionProvider"])
        self.assertEqual(so.intra_op_num_threads, 4)
        self.assertEqual(so.graph_optimization_level, "ORT_ENABLE_ALL")

    def test_env_override_physical_cores(self):
        with patch.dict(os.environ, {"AMADEUS_ORT_PHYSICAL_CORES": "6"}):
            self.assertEqual(detect_physical_cores(), 6)

    def test_real_onnxruntime_session_options_accept_spin_entries(self):
        import onnxruntime as ort

        providers, so = build_ort_session_config(WorkloadClass.TURN_DETECTOR, physical_cores=8, ort_module=ort)
        self.assertEqual(providers, ["CPUExecutionProvider"])
        self.assertEqual(so.inter_op_num_threads, 1)
        self.assertEqual(so.intra_op_num_threads, 2)
        self.assertEqual(so.get_session_config_entry("session.intra_op.allow_spinning"), "0")
        self.assertEqual(so.get_session_config_entry("session.inter_op.allow_spinning"), "0")


if __name__ == "__main__":
    unittest.main()
