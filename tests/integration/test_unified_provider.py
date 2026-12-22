"""Tests for the unified seven-model provider (src.integration.adapters)."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integration.adapters import UnifiedModelProvider  # noqa: E402
from src.integration.model_registry import GROUPS, MODEL_IDS, MODEL_SPECS  # noqa: E402

from GAME.game2048 import Board, Game2048  # noqa: E402

GOLDEN = json.loads((Path(__file__).parent / "data" / "inference_golden.json").read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _game(exponents) -> Game2048:
    return Game2048.from_board(Board.from_exponents(exponents), seed=0)


class UnifiedProviderRealModelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provider = UnifiedModelProvider()
        cls.models = cls.provider.list_models()

    def test_list_models_returns_the_seven_registered_models_grouped(self):
        self.assertEqual([m["id"] for m in self.models], list(MODEL_IDS))
        self.assertEqual(len(self.models), 7)
        self.assertEqual([m["group"] for m in self.models], [
            "Reproduce (2014)", "Reproduce (2014)", "Reproduce (2014)", "Deep RL", "Deep RL",
            "Post-Decision TD (500k)", "Post-Decision TD (500k)",
        ])
        self.assertEqual([m["group_order"] for m in self.models], [0, 0, 0, 1, 1, 2, 2])
        adapter_by_group = {
            "Reproduce (2014)": "reproduce",
            "Deep RL": "deep_rl",
            "Post-Decision TD (500k)": "post_decision",
        }
        for model in self.models:
            self.assertIs(model.get("available"), True, model)
            self.assertIn(model["group"], GROUPS)
            self.assertTrue(model["name"])
            self.assertTrue(model["algorithm"])
            self.assertTrue(Path(model["path"]).is_file())
            self.assertNotIn("error", model)
            self.assertEqual(model["adapter"], adapter_by_group[model["group"]])
        names = [m["name"] for m in self.models]
        self.assertEqual(names, [
            "Q-Learning", "TD-State", "TD-Afterstate", "FC-CNN+TD-Afterstate", "FC-CNN+Double DQN",
            "Post-Decision TD-Afterstate", "Post-Decision Coupled Dual-TD",
        ])

    def test_all_seven_checkpoints_select_and_choose_legal_actions(self):
        for model_id in MODEL_IDS:
            with self.subTest(model_id=model_id):
                descriptor = self.provider.select_model(model_id)
                self.assertEqual(descriptor["id"], model_id)
                self.assertEqual(self.provider.selected_id, model_id)
                self.assertEqual(self.provider.selected_model["id"], model_id)
                for board in GOLDEN["boards"][:4]:
                    game = _game(board["exponents"])
                    action = self.provider.choose_action(game)
                    legal = [int(a) for a in game.legal_actions()]
                    self.assertIn(int(action), legal)

    def test_checkpoint_files_are_never_modified_by_listing_loading_or_using(self):
        paths = [Path(spec.checkpoint_path()) for spec in MODEL_SPECS]
        before = {str(p): (_sha256(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths}
        provider = UnifiedModelProvider()
        for model_id in MODEL_IDS:
            provider.select_model(model_id)
            provider.choose_action(_game(GOLDEN["boards"][0]["exponents"]))
        after = {str(p): (_sha256(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths}
        self.assertEqual(before, after)

    def test_unknown_model_id_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.provider.select_model("not-a-model")


class UnifiedProviderUnavailableModelTests(unittest.TestCase):
    def test_missing_checkpoints_are_listed_as_unavailable_with_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "no-such-checkpoints"
            provider = UnifiedModelProvider(
                reproduce_checkpoint_dir=missing / "reproduce",
                deep_rl_checkpoint_root=missing / "deep-rl",
                post_decision_checkpoint_dir=missing / "post_decision",
            )
            models = provider.list_models()
            self.assertEqual([m["id"] for m in models], list(MODEL_IDS))
            group_by_order = {0: "Reproduce (2014)", 1: "Deep RL", 2: "Post-Decision TD (500k)"}
            path_token = {0: "reproduce", 1: "deep-rl", 2: "post_decision"}
            for model in models:
                self.assertIs(model["available"], False)
                self.assertIn("checkpoint not found", model["error"])
                self.assertIn(path_token[model["group_order"]], model["error"])
                self.assertEqual(model["group"], group_by_order[model["group_order"]])
            with self.assertRaises(RuntimeError) as ctx:
                provider.select_model("q-learning")
            self.assertIn("unavailable", str(ctx.exception))
            self.assertIn("checkpoint not found", str(ctx.exception))
            self.assertIsNone(provider.selected_id)
            with self.assertRaises(RuntimeError):
                provider.choose_action(_game(GOLDEN["boards"][0]["exponents"]))

    def test_one_missing_branch_does_not_hide_or_fall_back_to_the_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = UnifiedModelProvider(deep_rl_checkpoint_root=Path(tmp) / "no-deep-rl")
            models = {m["id"]: m for m in provider.list_models()}
            self.assertTrue(all(models[i]["available"] for i in MODEL_IDS[:3]))
            self.assertFalse(models["fc_cnn_td_afterstate"]["available"])
            self.assertFalse(models["fc_cnn_double_dqn"]["available"])
            self.assertIn("checkpoint not found", models["fc_cnn_double_dqn"]["error"])
            self.provider_select_works(provider)
            with self.assertRaises(RuntimeError):
                provider.select_model("fc_cnn_double_dqn")
            # A failed selection must not silently switch to another model.
            self.assertEqual(provider.selected_id, "q-learning")
            game = _game(GOLDEN["boards"][0]["exponents"])
            self.assertIn(int(provider.choose_action(game)), [int(a) for a in game.legal_actions()])

    @staticmethod
    def provider_select_works(provider):
        descriptor = provider.select_model("q-learning")
        assert descriptor["id"] == "q-learning"


class UnifiedProviderServerWiringTests(unittest.TestCase):
    def test_game_application_models_payload_keeps_groups_and_available(self):
        from GAME.server import GameApplication

        app = GameApplication(provider=UnifiedModelProvider(), seed=7, quiet=True)
        payload = app.models_payload()
        self.assertTrue(payload["available"])
        self.assertEqual(len(payload["models"]), 7)
        self.assertEqual([m["group"] for m in payload["models"]], [
            "Reproduce (2014)", "Reproduce (2014)", "Reproduce (2014)", "Deep RL", "Deep RL",
            "Post-Decision TD (500k)", "Post-Decision TD (500k)",
        ])
        self.assertTrue(all(m["available"] for m in payload["models"]))
        step = app.auto_step()
        self.assertIn(step["model_id"], MODEL_IDS)
        self.assertIn(step["action"], ("up", "right", "down", "left"))

    def test_game_application_can_select_each_group_through_the_unified_provider(self):
        from GAME.server import GameApplication

        app = GameApplication(provider=UnifiedModelProvider(), seed=11, quiet=True)
        group_by_model = {
            "td-afterstate": "Reproduce (2014)",
            "fc_cnn_double_dqn": "Deep RL",
            "post_decision_td_afterstate": "Post-Decision TD (500k)",
            "post_decision_td_coupled_dual": "Post-Decision TD (500k)",
        }
        for model_id, expected_group in group_by_model.items():
            result = app.select_model(model_id)
            self.assertEqual(result["selected"], model_id)
            self.assertEqual(result["model"]["group"], expected_group)
            step = app.auto_step()
            self.assertEqual(step["model_id"], model_id)
            self.assertFalse(step["fallback"])


class UnifiedProviderPostDecisionTests(unittest.TestCase):
    """The post_decision models are part of the default unified seven-model provider."""

    def test_post_decision_models_are_listed_and_selectable_in_the_default_provider(self):
        provider = UnifiedModelProvider()
        post = [m for m in provider.list_models() if m["group"] == "Post-Decision TD (500k)"]
        self.assertEqual(
            [m["id"] for m in post],
            ["post_decision_td_afterstate", "post_decision_td_coupled_dual"],
        )
        self.assertTrue(all(m["available"] for m in post))
        for model in post:
            self.assertEqual(model["group_order"], 2)
            self.assertEqual(model["adapter"], "post_decision")
            self.assertEqual(model["trained_games"], 500000)
            self.assertIsNotNone(model.get("win_rate"))
            descriptor = provider.select_model(model["id"])
            self.assertEqual(descriptor["id"], model["id"])
            game = _game(GOLDEN["boards"][0]["exponents"])
            action = provider.choose_action(game)
            self.assertIn(int(action), [int(a) for a in game.legal_actions()])

    def test_game_application_payload_includes_post_decision_group(self):
        from GAME.server import GameApplication

        app = GameApplication(provider=UnifiedModelProvider(), seed=7, quiet=True)
        payload = app.models_payload()
        post = [m for m in payload["models"] if m["group"] == "Post-Decision TD (500k)"]
        self.assertEqual([m["id"] for m in post], [
            "post_decision_td_afterstate", "post_decision_td_coupled_dual",
        ])
        for model_id in ("post_decision_td_afterstate", "post_decision_td_coupled_dual"):
            result = app.select_model(model_id)
            self.assertEqual(result["selected"], model_id)
            step = app.auto_step()
            self.assertEqual(step["model_id"], model_id)
            self.assertFalse(step["fallback"])


if __name__ == "__main__":
    unittest.main()
