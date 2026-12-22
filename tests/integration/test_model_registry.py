"""Tests for the explicit seven-model registry (src.integration.model_registry)."""
from __future__ import annotations

import unittest
from pathlib import Path

from src.integration.model_registry import (
    ADAPTERS,
    DEEP_RL_ADAPTER,
    DEEP_RL_GROUP,
    GROUPS,
    MODEL_IDS,
    MODEL_SPECS,
    POST_DECISION_ADAPTER,
    POST_DECISION_GROUP,
    REPRODUCE_ADAPTER,
    REPRODUCE_GROUP,
    ModelSpec,
    checkpoint_path,
    get_model_spec,
    grouped_registry,
    registry_entries,
    validate_registry,
)

ROOT = Path(__file__).resolve().parents[2]


class RegistryTests(unittest.TestCase):
    def test_seven_models_in_required_grouped_order(self):
        self.assertEqual(
            MODEL_IDS,
            (
                "q-learning",
                "td-state",
                "td-afterstate",
                "fc_cnn_td_afterstate",
                "fc_cnn_double_dqn",
                "post_decision_td_afterstate",
                "post_decision_td_coupled_dual",
            ),
        )
        self.assertEqual(GROUPS, ("Reproduce (2014)", "Deep RL", "Post-Decision TD (500k)"))
        self.assertEqual([spec.group for spec in MODEL_SPECS], [
            "Reproduce (2014)",
            "Reproduce (2014)",
            "Reproduce (2014)",
            "Deep RL",
            "Deep RL",
            "Post-Decision TD (500k)",
            "Post-Decision TD (500k)",
        ])
        self.assertEqual([spec.group_order for spec in MODEL_SPECS], [0, 0, 0, 1, 1, 2, 2])

    def test_display_names_distinguish_both_td_afterstate_models(self):
        names = {spec.id: spec.name for spec in MODEL_SPECS}
        self.assertEqual(names["td-afterstate"], "TD-Afterstate")
        self.assertEqual(names["fc_cnn_td_afterstate"], "FC-CNN+TD-Afterstate")
        self.assertNotEqual(names["td-afterstate"], names["fc_cnn_td_afterstate"])
        self.assertEqual(names["q-learning"], "Q-Learning")
        self.assertEqual(names["td-state"], "TD-State")
        self.assertEqual(names["fc_cnn_double_dqn"], "FC-CNN+Double DQN")
        self.assertEqual(names["post_decision_td_afterstate"], "Post-Decision TD-Afterstate")
        self.assertEqual(names["post_decision_td_coupled_dual"], "Post-Decision Coupled Dual-TD")

    def test_registry_records_algorithm_adapter_and_relative_checkpoint(self):
        for spec in MODEL_SPECS:
            self.assertIsInstance(spec, ModelSpec)
            self.assertTrue(spec.algorithm)
            self.assertTrue(spec.algorithm_label)
            self.assertIn(spec.adapter, ADAPTERS)
            self.assertFalse(Path(spec.checkpoint).is_absolute(), spec.checkpoint)
            self.assertNotIn("\\", spec.checkpoint)
            self.assertNotIn("..", Path(spec.checkpoint).parts)
            self.assertTrue(spec.checkpoint.startswith("outputs/checkpoints/"))
            self.assertNotIn("/cache/", spec.checkpoint)
        self.assertEqual(MODEL_SPECS[0].adapter, REPRODUCE_ADAPTER)
        self.assertEqual(MODEL_SPECS[4].adapter, DEEP_RL_ADAPTER)
        self.assertEqual(MODEL_SPECS[-1].adapter, POST_DECISION_ADAPTER)
        self.assertEqual(
            [spec.checkpoint for spec in MODEL_SPECS],
            [
                "outputs/checkpoints/reproduce/q-learning.npz",
                "outputs/checkpoints/reproduce/td-state.npz",
                "outputs/checkpoints/reproduce/td-afterstate.npz",
                "outputs/checkpoints/deep-rl/fc_cnn_td_afterstate/final.pt",
                "outputs/checkpoints/deep-rl/fc_cnn_double_dqn/final.pt",
                "outputs/checkpoints/post_decision_td_afterstate.npz",
                "outputs/checkpoints/post_decision_td_coupled_dual.npz",
            ],
        )

    def test_checkpoint_paths_resolve_to_existing_read_only_assets(self):
        for spec in MODEL_SPECS:
            path = checkpoint_path(spec)
            self.assertTrue(path.is_file(), str(path))
            self.assertTrue(path.resolve().is_relative_to(ROOT.resolve()))
            self.assertEqual(checkpoint_path(spec.id), path)

    def test_grouped_registry_and_lookup_helpers(self):
        self.assertEqual(set(grouped_registry()), set(GROUPS))
        self.assertEqual(len(grouped_registry()[REPRODUCE_GROUP]), 3)
        self.assertEqual(len(grouped_registry()[DEEP_RL_GROUP]), 2)
        self.assertEqual(len(grouped_registry()[POST_DECISION_GROUP]), 2)
        self.assertEqual(get_model_spec("td-state").name, "TD-State")
        with self.assertRaises(KeyError):
            get_model_spec("does-not-exist")
        entries = registry_entries()
        self.assertEqual([entry["id"] for entry in entries], list(MODEL_IDS))
        for entry in entries:
            for key in ("name", "group", "algorithm", "checkpoint", "adapter"):
                self.assertIn(key, entry)

    def test_registry_has_no_cache_or_temporary_entries(self):
        for spec in MODEL_SPECS:
            self.assertNotIn("cache", spec.checkpoint.lower())
            self.assertTrue(spec.checkpoint.endswith((".npz", ".pt")))
        self.assertEqual(len({spec.checkpoint for spec in MODEL_SPECS}), 7)

    def test_validate_registry_rejects_duplicates_bad_groups_and_absolute_paths(self):
        good = MODEL_SPECS[0]
        with self.assertRaises(ValueError):
            validate_registry([good, good])
        with self.assertRaises(ValueError):
            validate_registry([ModelSpec(**{**good.__dict__, "group": "Other"})])
        with self.assertRaises(ValueError):
            validate_registry([ModelSpec(**{**good.__dict__, "adapter": "other"})])
        with self.assertRaises(ValueError):
            validate_registry([ModelSpec(**{**good.__dict__, "checkpoint": "C:/abs/x.npz"})])
        validate_registry()


if __name__ == "__main__":
    unittest.main()
