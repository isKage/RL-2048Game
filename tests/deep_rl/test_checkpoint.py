"""Tests for atomic checkpoint / JSON / text helpers and RNG snapshots.

``save_checkpoint`` writes a temp sibling then ``os.replace``s it, so an
interrupted write never leaves a half-written target; successful writes must
leave no ``*.tmp-*`` files behind.  The roundtrip must preserve torch tensors,
numpy arrays/state and RNG snapshots needed to resume the exact same run.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    atomic_write_json,
    atomic_write_text,
    load_checkpoint,
    numpy_rng_state,
    read_json,
    restore_numpy_rng,
    restore_torch_rng,
    save_checkpoint,
    snapshot_torch_rng,
)


def _tmp_leftovers(directory: Path) -> list[str]:
    return [p.name for p in directory.rglob("*") if ".tmp-" in p.name]


class _TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="deep_rl_test_")
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)


class TestCheckpointRoundtrip(_TempDirTestCase):
    def _payload(self):
        return {
            "method": "fc_cnn_double_dqn",
            "algorithm": "double_dqn",
            "training_games": 12345,
            "env_steps": 67890,
            "resume_count": 2,
            "config": {"gamma": 1.0, "batch_size": 32, "method": "fc_cnn_double_dqn"},
            "model_state": {
                "global_fc1.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
                "global_fc1.bias": torch.tensor([0.5, -0.5, 0.25], dtype=torch.float64),
                "head.weight": torch.linspace(-1.0, 1.0, 8).reshape(2, 4),
            },
            "target_model_state": {"head.weight": torch.zeros(2, 4)},
            "optimizer_state": {
                "step": 99,
                "exp_avg": torch.ones(3, 4),
                "state_numpy": np.arange(6, dtype=np.int64).reshape(2, 3),
            },
            "replay_state": {
                "states": np.zeros((5, 16), dtype=np.uint8),
                "rewards": np.linspace(0.0, 4.0, 5, dtype=np.float32),
                "done": np.array([False, False, True, False, True]),
                "capacity": 1_000_000,
                "write_index": 5,
            },
            "rng": {"torch": torch.arange(8, dtype=torch.uint8)},
            "history": [{"game": 0, "score": 100}, {"game": 10000, "score": 1500}],
            "extra": {"flag": True, "none": None, "nested": [1, 2, [3, 4]]},
        }

    def test_save_load_preserves_tensors_and_numpy_arrays(self):
        path = self.dir / "nested" / "resume.pt"
        returned = save_checkpoint(path, self._payload())
        self.assertEqual(Path(returned), path)
        self.assertTrue(path.exists())
        self.assertGreater(path.stat().st_size, 0)
        loaded = load_checkpoint(path)
        self.assertIsInstance(loaded, dict)
        self.assertEqual(loaded["format_version"], CHECKPOINT_FORMAT_VERSION)
        self.assertIn("saved_at", loaded)
        self.assertIsInstance(loaded["saved_at"], str)
        self.assertTrue(loaded["saved_at"])

        payload = self._payload()
        for key in ("method", "algorithm", "training_games", "env_steps", "resume_count", "config", "history", "extra"):
            self.assertEqual(loaded[key], payload[key], msg=key)
        # torch tensors: exact values and dtypes
        for name, tensor in payload["model_state"].items():
            self.assertIsInstance(loaded["model_state"][name], torch.Tensor)
            self.assertTrue(torch.equal(loaded["model_state"][name], tensor), msg=name)
            self.assertEqual(loaded["model_state"][name].dtype, tensor.dtype)
        self.assertTrue(
            torch.equal(
                loaded["target_model_state"]["head.weight"],
                payload["target_model_state"]["head.weight"],
            )
        )
        self.assertEqual(loaded["optimizer_state"]["step"], 99)
        self.assertTrue(torch.equal(loaded["optimizer_state"]["exp_avg"], torch.ones(3, 4)))
        # numpy arrays
        for key, arr in payload["replay_state"].items():
            if isinstance(arr, np.ndarray):
                self.assertIsInstance(loaded["replay_state"][key], np.ndarray)
                np.testing.assert_array_equal(loaded["replay_state"][key], arr)
                self.assertEqual(loaded["replay_state"][key].dtype, arr.dtype)
            else:
                self.assertEqual(loaded["replay_state"][key], arr, msg=key)
        self.assertTrue(torch.equal(loaded["rng"]["torch"], payload["rng"]["torch"]))
        self.assertEqual(_tmp_leftovers(self.dir), [])

    def test_default_format_version_and_explicit_version_preserved(self):
        path = self.dir / "default.pt"
        save_checkpoint(path, {"x": 1})
        self.assertEqual(load_checkpoint(path)["format_version"], CHECKPOINT_FORMAT_VERSION)
        self.assertEqual(CHECKPOINT_FORMAT_VERSION, 1)

        path2 = self.dir / "custom.pt"
        save_checkpoint(path2, {"format_version": 42, "x": 2})
        self.assertEqual(load_checkpoint(path2)["format_version"], 42)

    def test_overwrite_existing_checkpoint(self):
        path = self.dir / "latest.pt"
        save_checkpoint(path, {"value": 1, "tensor": torch.ones(2), "stale_key": "old"})
        first = load_checkpoint(path)
        self.assertEqual(first["value"], 1)
        self.assertIn("stale_key", first)

        save_checkpoint(path, {"value": 2, "tensor": torch.zeros(3)})
        second = load_checkpoint(path)
        self.assertEqual(second["value"], 2)
        self.assertNotIn("stale_key", second)
        self.assertEqual(tuple(second["tensor"].shape), (3,))
        self.assertTrue(torch.equal(second["tensor"], torch.zeros(3)))
        self.assertEqual([p.name for p in self.dir.iterdir()], ["latest.pt"])
        self.assertEqual(_tmp_leftovers(self.dir), [])

    def test_creates_parent_directories(self):
        path = self.dir / "a" / "b" / "c" / "final.pt"
        self.assertFalse(path.parent.exists())
        save_checkpoint(path, {"ok": True})
        self.assertTrue(path.exists())
        self.assertEqual(load_checkpoint(path)["ok"], True)

    def test_load_missing_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.dir / "does_not_exist.pt")
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.dir / "sub" / "nope.pt", map_location="cpu")

    def test_non_dict_payload_raises_value_error(self):
        path = self.dir / "not_a_dict.pt"
        torch.save([1, 2, 3], path)
        with self.assertRaises(ValueError):
            load_checkpoint(path)

    def test_map_location_is_accepted(self):
        path = self.dir / "map.pt"
        save_checkpoint(path, {"t": torch.arange(4)})
        loaded = load_checkpoint(path, map_location="cpu")
        self.assertTrue(torch.equal(loaded["t"], torch.arange(4)))


class TestAtomicWrite(_TempDirTestCase):
    def test_atomic_write_text_roundtrip_and_overwrite(self):
        path = self.dir / "logs" / "notes.txt"
        text = "第一行\nsecond line\nthird\tline\n"
        returned = atomic_write_text(path, text)
        self.assertEqual(Path(returned), path)
        self.assertTrue(path.exists())
        self.assertEqual(path.read_text(encoding="utf-8"), text)
        self.assertEqual(_tmp_leftovers(self.dir), [])

        atomic_write_text(path, "short")
        self.assertEqual(path.read_text(encoding="utf-8"), "short")
        self.assertEqual([p.name for p in path.parent.iterdir()], ["notes.txt"])
        self.assertEqual(_tmp_leftovers(self.dir), [])

        # empty text is a valid write
        atomic_write_text(path, "")
        self.assertEqual(path.read_text(encoding="utf-8"), "")
        self.assertEqual(_tmp_leftovers(self.dir), [])

    def test_atomic_write_text_explicit_encoding(self):
        path = self.dir / "latin1.txt"
        atomic_write_text(path, "caf\xe9", encoding="latin-1")
        self.assertEqual(path.read_bytes(), b"caf\xe9")
        self.assertEqual(_tmp_leftovers(self.dir), [])

    def test_atomic_write_json_roundtrip_with_numpy_types(self):
        path = self.dir / "metrics" / "summary.json"
        data = {
            "method": "fc_cnn_td_afterstate",
            "note": "中文说明",
            "count": 12,
            "numpy_int": np.int64(7),
            "numpy_float": np.float32(0.5),
            "numpy_bool": np.bool_(True),
            "array": np.array([[1, 2], [3, 4]], dtype=np.int32),
            "path": self.dir / "x.pt",
            "tags": {"b", "a"},
            "nested": {"none": None, "list": [1, 2.5, False]},
        }
        returned = atomic_write_json(path, data)
        self.assertEqual(Path(returned), path)
        raw = path.read_text(encoding="utf-8")
        self.assertTrue(raw.endswith("\n"))
        self.assertIn("中文说明", raw)  # ensure_ascii=False
        self.assertIn('\n  "method"', raw)  # default indent=2
        loaded = read_json(path)
        self.assertEqual(
            loaded,
            {
                "method": "fc_cnn_td_afterstate",
                "note": "中文说明",
                "count": 12,
                "numpy_int": 7,
                "numpy_float": 0.5,
                "numpy_bool": True,
                "array": [[1, 2], [3, 4]],
                "path": str(self.dir / "x.pt"),
                "tags": ["a", "b"],
                "nested": {"none": None, "list": [1, 2.5, False]},
            },
        )
        self.assertEqual(_tmp_leftovers(self.dir), [])

        # overwrite existing file
        atomic_write_json(path, {"a": 1})
        self.assertEqual(read_json(path), {"a": 1})
        self.assertNotIn("numpy_int", path.read_text(encoding="utf-8"))
        self.assertEqual([p.name for p in path.parent.iterdir()], ["summary.json"])
        self.assertEqual(_tmp_leftovers(self.dir), [])

    def test_atomic_write_json_indent(self):
        path = self.dir / "indent.json"
        atomic_write_json(path, {"a": [1, 2]}, indent=4)
        raw = path.read_text(encoding="utf-8")
        self.assertEqual(json.loads(raw), {"a": [1, 2]})
        self.assertIn('    "a"', raw)
        self.assertEqual(_tmp_leftovers(self.dir), [])

    def test_atomic_write_json_failure_keeps_previous_file(self):
        path = self.dir / "keep.json"
        atomic_write_json(path, {"ok": True})
        before = path.read_bytes()
        with self.assertRaises(TypeError):
            atomic_write_json(path, {"bad": object()})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(read_json(path), {"ok": True})
        self.assertEqual([p.name for p in self.dir.iterdir()], ["keep.json"])
        self.assertEqual(_tmp_leftovers(self.dir), [])

    def test_read_json_missing_raises(self):
        with self.assertRaises(FileNotFoundError):
            read_json(self.dir / "missing.json")


class TestRNGStateRoundtrip(_TempDirTestCase):
    def test_torch_rng_snapshot_restore(self):
        torch.manual_seed(1234)
        snapshot = snapshot_torch_rng()
        self.assertIsInstance(snapshot, dict)
        self.assertIn("cpu", snapshot)
        self.assertIsInstance(snapshot["cpu"], torch.Tensor)
        expected = torch.rand(8)

        torch.manual_seed(999)
        _ = torch.rand(3)
        restore_torch_rng(snapshot)
        actual = torch.rand(8)
        self.assertTrue(torch.equal(actual, expected))

        # restore is repeatable
        restore_torch_rng(snapshot)
        self.assertTrue(torch.equal(torch.rand(8), expected))

    def test_torch_rng_snapshot_survives_checkpoint(self):
        torch.manual_seed(4321)
        snapshot = snapshot_torch_rng()
        expected = torch.rand(5)
        path = self.dir / "rng.pt"
        save_checkpoint(path, {"rng": snapshot})
        loaded = load_checkpoint(path)
        torch.manual_seed(1)
        _ = torch.rand(2)
        restore_torch_rng(loaded["rng"])
        self.assertTrue(torch.equal(torch.rand(5), expected))

    def test_restore_torch_rng_none_is_noop(self):
        torch.manual_seed(17)
        before = torch.get_rng_state().clone()
        restore_torch_rng(None)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        a = torch.rand(4)
        torch.set_rng_state(before)
        b = torch.rand(4)
        self.assertTrue(torch.equal(a, b))

    def test_numpy_rng_state_roundtrip(self):
        rng = np.random.default_rng(1234)
        state = numpy_rng_state(rng)
        self.assertIsInstance(state, dict)
        self.assertIn("state", state)
        expected = np.random.default_rng(1234).random(6)
        np.testing.assert_array_equal(rng.random(6), expected)

        other = np.random.default_rng(0)
        restore_numpy_rng(other, state)
        np.testing.assert_array_equal(other.random(6), expected)

        # repeatable, and the snapshot is independent of further advances
        restore_numpy_rng(other, state)
        np.testing.assert_array_equal(other.random(6), expected)
        _ = rng.random(10)  # advance the original generator
        restore_numpy_rng(other, state)
        np.testing.assert_array_equal(other.random(6), expected)

    def test_numpy_rng_state_survives_checkpoint(self):
        rng = np.random.default_rng(77)
        state = numpy_rng_state(rng)
        expected = rng.random(4)
        path = self.dir / "np_rng.pt"
        save_checkpoint(path, {"numpy_rng": state})
        loaded = load_checkpoint(path)
        restored = np.random.default_rng(0)
        restore_numpy_rng(restored, loaded["numpy_rng"])
        np.testing.assert_array_equal(restored.random(4), expected)

    def test_both_rng_streams_survive_a_combined_checkpoint(self):
        torch.manual_seed(2026)
        np_rng = np.random.default_rng(2026)
        payload = {
            "rng": snapshot_torch_rng(),
            "numpy_rng": numpy_rng_state(np_rng),
        }
        expected_torch = torch.rand(4)
        expected_numpy = np_rng.random(4)
        path = self.dir / "both.pt"
        save_checkpoint(path, payload)
        loaded = load_checkpoint(path)
        torch.manual_seed(1)
        restore_torch_rng(loaded["rng"])
        restored_np = np.random.default_rng(1)
        restore_numpy_rng(restored_np, loaded["numpy_rng"])
        self.assertTrue(torch.equal(torch.rand(4), expected_torch))
        np.testing.assert_array_equal(restored_np.random(4), expected_numpy)


if __name__ == "__main__":
    unittest.main()
