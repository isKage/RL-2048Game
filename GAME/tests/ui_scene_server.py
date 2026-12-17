"""Scene server for UI screenshots / E2E (test harness, NOT production).

Starts the GAME server with a preloaded board so screenshots can show mid-game,
game-over and win states deterministically.  Run::

    python GAME/tests/ui_scene_server.py --scene midgame --port 8793 --seed 7
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GAME.game2048 import Action, Game2048  # noqa: E402
from GAME.server import create_app  # noqa: E402
from GAME.tests.mock_provider import DEMO_MODELS, MockPolicyProvider  # noqa: E402

MIDGAME = [
    [256, 128, 64, 32],
    [16, 32, 8, 4],
    [8, 16, 4, 2],
    [2, 4, 2, 0],
]

GAMEOVER = [
    [512, 256, 128, 64],
    [64, 128, 256, 512],
    [128, 64, 32, 16],
    [16, 32, 8, 4],
]

NEAR_WIN = [
    [1024, 1024, 64, 32],
    [128, 256, 8, 4],
    [16, 32, 4, 2],
    [2, 4, 2, 0],
]

#: Has an immediate LEFT merge (128+128 -> 256): useful to show that reduced-motion
#: mode snaps the result without particles / animated transitions.
REDUCED = [
    [128, 128, 64, 32],
    [16, 32, 8, 4],
    [8, 16, 4, 2],
    [2, 4, 2, 0],
]

#: Five-model selector scene: descriptors carry the optional ``group`` /
#: ``group_order`` fields of the unified integration provider.  The list order is
#: deliberately NOT the display order, so the UI must sort by ``group_order``.
GROUPED_MODELS = [
    {
        "id": "fc_cnn_td_afterstate",
        "name": "FC-CNN+TD-Afterstate",
        "algorithm": "FC-CNN + TD-afterstate",
        "group": "Deep RL",
        "group_order": 1,
        "trained_games": 500_000,
        "eval_games": 1_000,
        "win_rate": 0.963,
        "mean_score": 174_842,
        "description": "Deep RL scene fixture: FC-CNN global embedding + TD-afterstate.",
    },
    {
        "id": "q-learning",
        "name": "Q-Learning",
        "algorithm": "Q-learning",
        "group": "Reproduce (2014)",
        "group_order": 0,
        "trained_games": 500_000,
        "eval_games": 1_000,
        "win_rate": 0.515,
        "mean_score": 21_147,
        "description": "Reproduce (2014) scene fixture: Q-learning.",
    },
    {
        "id": "td-state",
        "name": "TD-State",
        "algorithm": "TD(0) state",
        "group": "Reproduce (2014)",
        "group_order": 0,
        "trained_games": 500_000,
        "eval_games": 1_000,
        "win_rate": 0.962,
        "mean_score": 70_600,
        "description": "Reproduce (2014) scene fixture: TD-state.",
    },
    {
        "id": "fc_cnn_double_dqn",
        "name": "FC-CNN+Double DQN",
        "algorithm": "FC-CNN + Double DQN",
        "group": "Deep RL",
        "group_order": 1,
        "trained_games": 250_000,
        "eval_games": 1_000,
        "win_rate": 0.900,
        "mean_score": 40_000,
        "description": "Deep RL scene fixture: FC-CNN global embedding + Double DQN.",
    },
    {
        "id": "td-afterstate",
        "name": "TD-Afterstate",
        "algorithm": "TD(0) afterstate",
        "group": "Reproduce (2014)",
        "group_order": 0,
        "trained_games": 500_000,
        "eval_games": 1_000,
        "win_rate": 0.924,
        "mean_score": 53_800,
        "description": "Reproduce (2014) scene fixture: TD-afterstate.",
    },
]

#: Same five models without ``group_order``: rendering must fall back to first appearance.
GROUPED_MODELS_NO_ORDER = [
    {key: value for key, value in model.items() if key != "group_order"}
    for model in GROUPED_MODELS
]

#: Grouped scene where the first listed model (Deep RL) and a Reproduce model are
#: flagged unavailable by the provider (missing checkpoint / load failure).  The
#: server must auto-select the first selectable model (q-learning) instead.
GROUPED_MODELS_UNAVAILABLE = [
    dict(
        model,
        available=False,
        error=("checkpoint not found: outputs/checkpoints/deep-rl/fc_cnn_td_afterstate/final.pt"
               if model["id"] == "fc_cnn_td_afterstate"
               else "load failed: checksum mismatch")
    ) if model["id"] in ("fc_cnn_td_afterstate", "td-state") else dict(model)
    for model in GROUPED_MODELS
]

#: Grouped scene where every model is flagged unavailable (all checkpoints missing).
GROUPED_MODELS_ALL_UNAVAILABLE = [
    dict(model, available=False, error="checkpoint missing or failed to load")
    for model in GROUPED_MODELS
]

#: One LEFT move from this full board merges row 4 and (with seed 7) leaves a terminal
#: board, so the AlwaysLeftProvider auto-play ends the game after exactly one step.
AUTO_LOSE = [
    [2, 4, 2, 4],
    [4, 2, 4, 2],
    [2, 4, 2, 16],
    [4, 2, 4, 4],
]


class AlwaysLeftProvider(MockPolicyProvider):
    """Demo provider whose models always choose LEFT (for the auto win flow)."""

    def choose_action(self, game: Game2048) -> Action:
        legal = game.board.legal_actions()
        if not legal:
            raise ValueError("no legal actions available: the game is over")
        return Action.LEFT if Action.LEFT in legal else legal[0]


def build(scene: str, seed: int):
    if scene == "midgame":
        provider = MockPolicyProvider()
        game = Game2048.from_board(MIDGAME, score=6480, moves=214, seed=seed)
    elif scene == "gameover":
        provider = MockPolicyProvider()
        game = Game2048.from_board(GAMEOVER, score=11860, moves=386, seed=seed)
    elif scene == "win":
        provider = MockPolicyProvider()
        game = Game2048.from_board(NEAR_WIN, score=20000, moves=412, seed=seed)
    elif scene == "auto-win":
        provider = AlwaysLeftProvider()
        game = Game2048.from_board(NEAR_WIN, score=20000, moves=412, seed=seed)
    elif scene == "reduced":
        provider = MockPolicyProvider()
        game = Game2048.from_board(REDUCED, score=4096, moves=180, seed=seed)
    elif scene == "gameover-fresh":
        provider = MockPolicyProvider()
        game = None
    elif scene == "plain":
        provider = None
        game = None
    elif scene == "grouped":
        provider = MockPolicyProvider(models=GROUPED_MODELS)
        game = None
    elif scene == "grouped-noorder":
        provider = MockPolicyProvider(models=GROUPED_MODELS_NO_ORDER)
        game = None
    elif scene == "grouped-unavailable":
        provider = MockPolicyProvider(models=GROUPED_MODELS_UNAVAILABLE)
        game = None
    elif scene == "grouped-all-unavailable":
        provider = MockPolicyProvider(models=GROUPED_MODELS_ALL_UNAVAILABLE)
        game = None
    elif scene == "auto-lose":
        provider = AlwaysLeftProvider()
        game = Game2048.from_board(AUTO_LOSE, score=1200, moves=300, seed=seed)
    else:
        raise SystemExit(f"unknown scene: {scene}")
    return provider, game


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene",
        default="midgame",
        choices=[
            "midgame", "gameover", "win", "auto-win", "reduced", "gameover-fresh", "plain",
            "grouped", "grouped-noorder", "grouped-unavailable", "grouped-all-unavailable",
            "auto-lose",
        ],
    )
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    provider, game = build(args.scene, args.seed)
    server = create_app(provider=provider, host="127.0.0.1", port=args.port, seed=args.seed, quiet=True)
    if game is not None:
        server.app.load_game(game)
    host, port = server.server_address[0], server.server_address[1]
    print(f"SCENE {args.scene} http://{host}:{port}/", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
