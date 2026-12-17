"""Migration inference parity: unified provider vs pre-migration golden actions."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GAME.game2048 import Board, Game2048  # noqa: E402
from src.integration.adapters import UnifiedModelProvider  # noqa: E402
from src.integration.model_registry import MODEL_IDS  # noqa: E402

GOLDEN_PATH = Path(__file__).parent / "data" / "inference_golden.json"


class FixedObservationParityTests(unittest.TestCase):
    """Greedy actions on 16 fixed boards must equal the pre-migration outputs.

    The golden file was recorded by running the pre-migration (git HEAD) provider
    modules -- now ``src.reproduce.serving.policy_provider.RLModelProvider`` and
    ``src.deep_rl.ui_adapter.DeepRLModelProvider`` -- on the same boards;
    see ``docs/structure-migration/inference-parity.json``.
    """

    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        cls.provider = UnifiedModelProvider()

    def test_registry_covers_every_golden_model(self):
        self.assertEqual(list(self.golden["expected_actions"]), list(MODEL_IDS))
        self.assertGreaterEqual(len(self.golden["boards"]), 8)

    def test_every_model_matches_the_pre_migration_actions_on_all_boards(self):
        for model_id in MODEL_IDS:
            self.provider.select_model(model_id)
            expected = self.golden["expected_actions"][model_id]
            self.assertEqual(len(expected), len(self.golden["boards"]))
            actual = []
            for board in self.golden["boards"]:
                game = Game2048.from_board(Board.from_exponents(board["exponents"]), seed=0)
                actual.append(int(self.provider.choose_action(game)))
            self.assertEqual(actual, expected, model_id)


if __name__ == "__main__":
    unittest.main()
