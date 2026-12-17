"""Path-layout tests for the migrated reproduce configs, outputs and requirements."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reproduce import config  # noqa: E402


class ReproduceLayoutTests(unittest.TestCase):
    def test_config_location_and_resolved_protocol_match_completed_experiment(self):
        for name in ("q_learning.yaml", "td_state.yaml", "td_afterstate.yaml"):
            self.assertTrue((ROOT / "configs" / "reproduce" / name).is_file(), name)
        summary = json.loads((ROOT / "outputs" / "logs" / "reproduce" / "training" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(config.resolved_protocol(), summary["protocol"])
        for algorithm in config.ALGORITHMS:
            sample = json.loads((ROOT / "outputs" / "logs" / "reproduce" / "training" / f"{algorithm}_run00.json").read_text(encoding="utf-8"))
            self.assertEqual(config.resolved_run_config(algorithm, 0), sample["config"])

    def test_only_new_reproduce_output_locations_are_configured(self):
        self.assertEqual(config.CHECKPOINT_DIR, ROOT / "outputs" / "checkpoints" / "reproduce")
        self.assertEqual(config.CHECKPOINT_CACHE_DIR, ROOT / "outputs" / "checkpoints" / "reproduce" / "cache")
        self.assertEqual(config.TRAIN_LOG_DIR, ROOT / "outputs" / "logs" / "reproduce" / "training")
        self.assertEqual(config.EVAL_LOG_DIR, ROOT / "outputs" / "logs" / "reproduce" / "evaluation")
        self.assertEqual(config.FIGURE_DIR, ROOT / "outputs" / "figures" / "reproduce")
        self.assertTrue(config.CHECKPOINT_DIR.is_dir())
        self.assertTrue(config.CHECKPOINT_CACHE_DIR.is_dir())
        self.assertTrue(config.TRAIN_LOG_DIR.is_dir())
        self.assertTrue(config.EVAL_LOG_DIR.is_dir())
        self.assertTrue(config.FIGURE_DIR.is_dir())
        for old in ("outputs/checkpoints/cache", "outputs/logs/training", "outputs/logs/evaluation"):
            self.assertFalse((ROOT / old).exists(), old)

    def test_three_promoted_checkpoints_are_at_the_reproduce_location(self):
        for name in ("q-learning.npz", "td-state.npz", "td-afterstate.npz"):
            self.assertTrue((config.CHECKPOINT_DIR / name).is_file(), name)
        for name in ("q-learning.npz", "td-state.npz", "td-afterstate.npz"):
            self.assertFalse((ROOT / "outputs" / "checkpoints" / name).exists(), name)

    def test_deep_rl_and_ui_assets_stay_in_their_own_directories(self):
        for method in ("fc_cnn_td_afterstate", "fc_cnn_double_dqn"):
            self.assertTrue((ROOT / "outputs" / "checkpoints" / "deep-rl" / method / "final.pt").is_file())
            self.assertTrue((ROOT / "outputs" / "logs" / "deep-rl" / method / "run_summary.json").is_file())
        self.assertTrue((ROOT / "outputs" / "figures" / "deep-rl" / "fc_cnn_double_dqn_curve.png").is_file())
        self.assertTrue((ROOT / "outputs" / "figures" / "ui" / "auto-mode.png").is_file())
        self.assertFalse((ROOT / "outputs" / "figures" / "reproduce" / "ui").exists())

    def test_requirements_are_unified_and_old_extra_file_is_gone(self):
        self.assertFalse((ROOT / "requirements-deep-rl.txt").exists())
        text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        lowered = text.lower()
        for requirement in ("numpy", "numba", "matplotlib", "pypdfium2", "pillow", "torch", "pyyaml"):
            self.assertIn(requirement, lowered)
        self.assertNotIn("requirements-deep-rl.txt", text)

    def test_root_config_module_is_gone_and_reproduce_config_is_the_code_half(self):
        self.assertFalse((ROOT / "config.py").exists())
        self.assertTrue((ROOT / "src" / "reproduce" / "config.py").is_file())

    def test_migration_manifest_records_required_fields(self):
        manifest = json.loads((ROOT / "docs" / "structure-migration-manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(len(manifest["files"]), 500)
        sample = manifest["files"][0]
        for key in ("old_path", "target_path", "size", "sha256", "category"):
            self.assertIn(key, sample)
        actions = manifest["summary"]["by_action"]
        self.assertGreater(actions.get("move", 0), 0)


if __name__ == "__main__":
    unittest.main()
