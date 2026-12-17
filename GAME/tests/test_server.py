"""Tests for GAME/server.py, GAME/run.py and the PolicyProvider protocol.

Standard library only (``unittest`` + ``http.client`` + ``subprocess``).  No real
network access is needed: every server binds ``127.0.0.1:0`` (an ephemeral port).

Run from the project root::

    python -m unittest GAME.tests.test_server -v
    python -m unittest discover -s GAME/tests -t . -v
"""

from __future__ import annotations

import http.client
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GAME.game2048 import Action, Board, Game2048  # noqa: E402
from GAME.server import (  # noqa: E402
    ApiError,
    GameApplication,
    PolicyProvider,
    _normalise_model,
    create_app,
)
from GAME.tests.mock_provider import MockPolicyProvider  # noqa: E402

RUN_PY = ROOT / "GAME" / "run.py"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class HttpResult:
    def __init__(self, status: int, headers: Mapping[str, str], body: bytes) -> None:
        self.status = status
        self.headers = dict(headers)
        self.body = body

    @property
    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


class ServerTestCase(unittest.TestCase):
    """Base class: ephemeral HTTP server with a temp static directory."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="game2048-test-")
        cls.tmp_dir = Path(cls._tmp.name)
        cls.static_dir = cls.tmp_dir / "static"
        (cls.static_dir / "css").mkdir(parents=True)
        (cls.static_dir / "js").mkdir(parents=True)
        (cls.static_dir / "index.html").write_text("<!doctype html><title>Test UI</title><h1>2048</h1>", encoding="utf-8")
        (cls.static_dir / "css" / "style.css").write_text("body { color: #234; }", encoding="utf-8")
        (cls.static_dir / "js" / "app.js").write_text("export const answer = 42;", encoding="utf-8")
        (cls.static_dir / "notes.txt").write_text("plain text asset", encoding="utf-8")
        (cls.tmp_dir / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
        cls.static_dirs: list[tempfile.TemporaryDirectory[str]] = []

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def start_server(
        self,
        provider: Any = None,
        *,
        seed: int | None = None,
        static_dir: Path | None = None,
    ) -> tuple[Any, str]:
        server = create_app(
            provider=provider,
            static_dir=static_dir or self.static_dir,
            host="127.0.0.1",
            port=0,
            seed=seed,
            quiet=True,
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()

        def cleanup() -> None:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.addCleanup(cleanup)
        host, port = server.server_address[0], server.server_address[1]
        return server, f"http://{host}:{port}"

    @staticmethod
    def request(
        base_url: str,
        method: str,
        path: str,
        body: Any = None,
        *,
        raw_body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResult:
        parts = urlsplit(base_url)
        connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=15)
        try:
            request_headers = dict(headers or {})
            payload: bytes | None
            if raw_body is not None:
                payload = raw_body
            elif body is not None:
                payload = json.dumps(body).encode("utf-8")
                request_headers.setdefault("Content-Type", "application/json")
            else:
                payload = None
            connection.request(method, path, body=payload, headers=request_headers)
            response = connection.getresponse()
            data = response.read()
            return HttpResult(response.status, dict(response.getheaders()), data)
        finally:
            connection.close()

    def get(self, base_url: str, path: str, **kwargs: Any) -> HttpResult:
        return self.request(base_url, "GET", path, **kwargs)

    def post(self, base_url: str, path: str, body: Any = None, **kwargs: Any) -> HttpResult:
        return self.request(base_url, "POST", path, body=body if body is not None else {}, **kwargs)


# --------------------------------------------------------------------------- #
# Model metadata normalisation
# --------------------------------------------------------------------------- #


class NormaliseModelTests(unittest.TestCase):
    def test_canonical_fields_pass_through(self) -> None:
        model = _normalise_model(
            {
                "id": "td_afterstate",
                "name": "TD-Afterstate",
                "algorithm": "TD(0) afterstate",
                "trained_games": 500000,
                "win_rate": 0.94,
                "mean_score": 18000,
                "extra_metric": "kept",
            }
        )
        self.assertEqual(model["id"], "td_afterstate")
        self.assertEqual(model["name"], "TD-Afterstate")
        self.assertEqual(model["algorithm"], "TD(0) afterstate")
        self.assertEqual(model["trained_games"], 500000)
        self.assertEqual(model["win_rate"], 0.94)
        self.assertEqual(model["mean_score"], 18000.0)
        self.assertEqual(model["extra_metric"], "kept")

    def test_aliases_are_mapped(self) -> None:
        model = _normalise_model(
            {
                "model_id": "q",
                "method": "Q-learning",
                "training_games": "500000",
                "winning_rate": "0.7",
                "total_score": 12000,
            }
        )
        self.assertEqual(model["id"], "q")
        self.assertEqual(model["name"], "q")
        self.assertEqual(model["algorithm"], "Q-learning")
        self.assertEqual(model["trained_games"], 500000)
        self.assertEqual(model["win_rate"], 0.7)
        self.assertEqual(model["mean_score"], 12000.0)

    def test_missing_id_gets_fallback(self) -> None:
        self.assertEqual(_normalise_model({"name": "Model X"}, 4)["id"], "Model X")
        self.assertEqual(_normalise_model({}, 3)["id"], "model-3")
        self.assertEqual(_normalise_model("plain-model", 0)["id"], "plain-model")

    def test_dataclass_input(self) -> None:
        @dataclass
        class ModelInfo:
            id: str
            name: str
            algorithm: str
            trained_games: int

        model = _normalise_model(ModelInfo("a", "A", "TD", 10))
        self.assertEqual(model["id"], "a")
        self.assertEqual(model["trained_games"], 10)
        self.assertEqual(model["win_rate"], None)

    def test_bad_numeric_values_become_none(self) -> None:
        model = _normalise_model({"id": "x", "trained_games": "many", "win_rate": "n/a"})
        self.assertIsNone(model["trained_games"])
        self.assertIsNone(model["win_rate"])

    def test_group_and_availability_fields_pass_through(self) -> None:
        model = _normalise_model(
            {
                "id": "fc_cnn_td_afterstate",
                "name": "FC-CNN+TD-Afterstate",
                "algorithm": "FC-CNN + TD-afterstate",
                "group": "Deep RL",
                "group_order": 1,
                "available": False,
                "error": "checkpoint missing: final.pt",
            }
        )
        self.assertEqual(model["group"], "Deep RL")
        self.assertEqual(model["group_order"], 1)
        self.assertIs(model["available"], False)
        self.assertEqual(model["error"], "checkpoint missing: final.pt")
        # Legacy provider payloads omit the optional fields entirely.
        legacy = _normalise_model({"id": "q"})
        self.assertNotIn("available", legacy)
        self.assertNotIn("group", legacy)


# --------------------------------------------------------------------------- #
# Manual-only server (standalone mode, no provider)
# --------------------------------------------------------------------------- #


class StandaloneServerTests(ServerTestCase):
    def setUp(self) -> None:
        self.server, self.base = self.start_server(provider=None, seed=2024)

    def test_health(self) -> None:
        res = self.get(self.base, "/api/health")
        self.assertEqual(res.status, 200)
        self.assertIn("application/json", res.headers["Content-Type"])
        self.assertEqual(res.headers.get("Cache-Control"), "no-store, max-age=0")
        data = res.json
        self.assertTrue(data["ok"])
        self.assertFalse(data["provider"])
        self.assertTrue(data["static_ok"])
        self.assertEqual(data["service"], "RL-2048Game / GAME")
        self.assertEqual(data["game_id"], 1)

    def test_state_has_snapshot_fields(self) -> None:
        res = self.get(self.base, "/api/state")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["board"]), 4)
        nonzero = [v for row in data["board"] for v in row if v]
        self.assertEqual(len(nonzero), 2)
        self.assertTrue(all(v in (2, 4) for v in nonzero))
        self.assertEqual(data["score"], 0)
        self.assertEqual(data["moves"], 0)
        self.assertFalse(data["won"])
        self.assertFalse(data["over"])
        self.assertEqual(data["game_id"], 1)
        self.assertEqual(data["seed"], 2024)
        self.assertIsInstance(data["legal_actions"], list)
        self.assertTrue(set(data["legal_actions"]) <= {"up", "right", "down", "left"})
        self.assertEqual(len(data["tile_ids"]), 4)
        ids = [tid for row in data["tile_ids"] for tid in row if tid]
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(set(ids)), 2)

    def test_models_empty_state_when_no_provider(self) -> None:
        res = self.get(self.base, "/api/models")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["ok"])
        self.assertFalse(data["available"])
        self.assertFalse(data["provider"])
        self.assertEqual(data["models"], [])
        self.assertIsNone(data["selected"])
        self.assertIn("manual", data["message"].lower())

    def test_auto_step_rejected_without_provider(self) -> None:
        res = self.post(self.base, "/api/auto/step")
        self.assertEqual(res.status, 409)
        data = res.json
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"], "no_provider")
        self.assertIn("snapshot", data)
        self.assertEqual(data["snapshot"]["game_id"], 1)
        # State unchanged.
        state = self.get(self.base, "/api/state").json
        self.assertEqual(state["moves"], 0)

    def test_select_model_rejected_without_provider(self) -> None:
        res = self.post(self.base, "/api/select-model", {"model": "td_afterstate"})
        self.assertEqual(res.status, 409)
        self.assertEqual(res.json["error"], "no_provider")

    def test_manual_move_round_trip(self) -> None:
        state = self.get(self.base, "/api/state").json
        action = state["legal_actions"][0]
        res = self.post(self.base, "/api/move", {"action": action})
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["ok"])
        # Top-level snapshot fields and nested aliases are both present.
        for key in ("board", "tile_ids", "score", "moves", "won", "over", "max_tile", "legal_actions", "game_id", "snapshot", "outcome"):
            self.assertIn(key, data)
        self.assertTrue(data["changed"])
        self.assertTrue(data["moved"])
        self.assertEqual(data["moves"], 1)
        self.assertEqual(data["action"], action)
        self.assertEqual(data["outcome"]["action"], action)
        self.assertTrue(data["outcome"]["moved"])
        self.assertEqual(data["snapshot"]["board"], data["board"])
        self.assertEqual(data["snapshot"]["moves"], 1)
        self.assertEqual(data["score"], data["outcome"]["score"])
        self.assertEqual(data["reward"], data["outcome"]["reward"])
        self.assertEqual(data["new_tile"], data["outcome"]["new_tile"])
        self.assertEqual(data["merged"], data["outcome"]["merges"])
        self.assertEqual(data["transitions"], data["outcome"]["transitions"])
        self.assertIsNotNone(data["new_tile"])
        self.assertIn(data["new_tile"]["value"], (2, 4))
        # The returned board equals the snapshot on the server.
        server_state = self.get(self.base, "/api/state").json
        self.assertEqual(server_state["board"], data["board"])
        self.assertEqual(server_state["moves"], 1)
        self.assertEqual(server_state["tile_ids"], data["tile_ids"])

    def test_move_with_all_direction_spellings(self) -> None:
        # Integer codes are accepted too (0=up, 1=right, 2=down, 3=left).
        res = self.post(self.base, "/api/move", {"action": 0})
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["action"], "up")
        res = self.post(self.base, "/api/move", {"action": "LEFT"})
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["action"], "left")

    def test_illegal_but_valid_move_is_noop(self) -> None:
        # Craft a state where LEFT is illegal: row 0 = [2,4,8,16], no other tiles.
        game = Game2048.from_board([[2, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4], seed=9)
        self.server.app.load_game(game)
        state = self.get(self.base, "/api/state").json
        self.assertNotIn("left", state["legal_actions"])
        res = self.post(self.base, "/api/move", {"action": "left"})
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertFalse(data["changed"])
        self.assertFalse(data["moved"])
        self.assertEqual(data["reward"], 0)
        self.assertIsNone(data["new_tile"])
        self.assertEqual(data["merged"], [])
        self.assertEqual(data["transitions"], [])
        self.assertEqual(data["moves"], 0)
        self.assertEqual(data["board"], state["board"])
        self.assertEqual(data["tile_ids"], state["tile_ids"])
        # RNG untouched: next legal move equals a reference game.
        ref = Game2048.from_board([[2, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4], seed=9)
        action = state["legal_actions"][0]
        expected = ref.move(action)
        res = self.post(self.base, "/api/move", {"action": action})
        self.assertEqual(res.json["board"], expected.board.grid)
        self.assertEqual(res.json["tile_ids"], ref.tile_ids)

    def test_invalid_action_errors(self) -> None:
        for body in ({"action": "north"}, {"action": None}, {"action": 9}, {"action": [1]}, {}):
            with self.subTest(body=body):
                res = self.post(self.base, "/api/move", body)
                self.assertEqual(res.status, 400)
                data = res.json
                self.assertFalse(data["ok"])
                self.assertEqual(data["error"], "invalid_action")
                self.assertIn("message", data)
        # State unchanged by rejected requests.
        self.assertEqual(self.get(self.base, "/api/state").json["moves"], 0)

    def test_invalid_json_errors(self) -> None:
        res = self.post(self.base, "/api/move", raw_body=b"{not json", headers={"Content-Type": "application/json"})
        self.assertEqual(res.status, 400)
        self.assertEqual(res.json["error"], "invalid_json")
        res = self.post(self.base, "/api/new", raw_body=b"[1, 2, 3]", headers={"Content-Type": "application/json"})
        self.assertEqual(res.status, 400)
        self.assertEqual(res.json["error"], "invalid_json")
        res = self.post(self.base, "/api/move", raw_body=b"\xff\xfe", headers={"Content-Type": "application/json"})
        self.assertEqual(res.status, 400)
        self.assertEqual(res.json["error"], "invalid_json")
        # Server is still alive and usable.
        self.assertEqual(self.get(self.base, "/api/health").status, 200)

    def test_new_game_seed_and_game_id(self) -> None:
        first = self.post(self.base, "/api/new", {"seed": 555}).json
        self.assertEqual(first["seed"], 555)
        self.assertEqual(first["moves"], 0)
        self.assertGreater(first["game_id"], 1)
        again = self.post(self.base, "/api/new", {"seed": 555}).json
        self.assertEqual(again["board"], first["board"])
        self.assertEqual(again["tile_ids"], first["tile_ids"])
        self.assertGreater(again["game_id"], first["game_id"])
        # No body at all -> a fresh random game, still valid.
        res = self.request(self.base, "POST", "/api/new")
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["moves"], 0)
        self.assertEqual(res.json["score"], 0)

    def test_new_game_invalid_seed(self) -> None:
        for seed in ("abc", True, [1], {"a": 1}):
            with self.subTest(seed=seed):
                res = self.post(self.base, "/api/new", {"seed": seed})
                self.assertEqual(res.status, 400)
                self.assertEqual(res.json["error"], "invalid_seed")

    def test_new_game_seed_zero_is_valid(self) -> None:
        res = self.post(self.base, "/api/new", {"seed": 0})
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["seed"], 0)
        ref = Game2048(seed=0)
        self.assertEqual(res.json["board"], ref.board.grid)

    def test_unknown_api_paths_and_methods(self) -> None:
        res = self.get(self.base, "/api/does-not-exist")
        self.assertEqual(res.status, 404)
        self.assertEqual(res.json["error"], "not_found")
        res = self.post(self.base, "/api/does-not-exist", {})
        self.assertEqual(res.status, 404)
        self.assertEqual(res.json["error"], "not_found")
        for path in ("/api/move", "/api/new", "/api/select-model", "/api/auto/step"):
            res = self.get(self.base, path)
            self.assertEqual(res.status, 405, msg=path)
            self.assertEqual(res.json["error"], "method_not_allowed")
        for path in ("/api/state", "/api/models", "/api/health"):
            res = self.post(self.base, path, {})
            self.assertEqual(res.status, 405, msg=path)
            self.assertEqual(res.json["error"], "method_not_allowed")

    def test_static_files(self) -> None:
        res = self.get(self.base, "/")
        self.assertEqual(res.status, 200)
        self.assertIn("text/html", res.headers["Content-Type"])
        self.assertIn("Test UI", res.text)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        res = self.get(self.base, "/index.html?v=123")
        self.assertEqual(res.status, 200)
        self.assertIn("Test UI", res.text)
        res = self.get(self.base, "/css/style.css")
        self.assertEqual(res.status, 200)
        self.assertIn("text/css", res.headers["Content-Type"])
        self.assertIn("charset=utf-8", res.headers["Content-Type"])
        res = self.get(self.base, "/js/app.js")
        self.assertEqual(res.status, 200)
        self.assertIn("javascript", res.headers["Content-Type"])
        res = self.get(self.base, "/notes.txt")
        self.assertEqual(res.status, 200)
        self.assertIn("plain text", res.text)
        res = self.get(self.base, "/missing-file.js")
        self.assertEqual(res.status, 404)
        self.assertEqual(res.json["error"], "not_found")

    def test_static_path_traversal_is_blocked(self) -> None:
        for path in (
            "/../secret.txt",
            "/%2e%2e/secret.txt",
            "/..%2fsecret.txt",
            "/css/../../secret.txt",
            "/%2e%2e%5csecret.txt",
            "/..\\secret.txt",
        ):
            with self.subTest(path=path):
                res = self.get(self.base, path)
                self.assertEqual(res.status, 404)
                self.assertNotIn("TOP SECRET", res.text)

    def test_head_and_options(self) -> None:
        res = self.request(self.base, "HEAD", "/")
        self.assertEqual(res.status, 200)
        self.assertEqual(res.body, b"")
        self.assertIn("text/html", res.headers["Content-Type"])
        res = self.request(self.base, "HEAD", "/api/health")
        self.assertEqual(res.status, 200)
        self.assertEqual(res.body, b"")
        res = self.request(self.base, "OPTIONS", "/api/state")
        self.assertEqual(res.status, 204)
        self.assertIn("POST", res.headers["Allow"])

    def test_multiple_moves_reach_consistent_state(self) -> None:
        moves = 0
        for _ in range(30):
            state = self.get(self.base, "/api/state").json
            if state["over"]:
                break
            action = state["legal_actions"][0]
            res = self.post(self.base, "/api/move", {"action": action})
            self.assertEqual(res.status, 200)
            data = res.json
            if data["changed"]:
                moves += 1
                self.assertEqual(data["moves"], moves)
            else:
                self.assertEqual(data["moves"], moves)
        final = self.get(self.base, "/api/state").json
        self.assertEqual(final["moves"], moves)
        self.assertEqual(final["over"], final["over"])
        self.assertEqual(final["over"], len(final["legal_actions"]) == 0)

    def test_concurrent_reads_are_safe(self) -> None:
        results: list[int] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker() -> None:
            try:
                for _ in range(5):
                    res = self.get(self.base, "/api/state")
                    with lock:
                        results.append(res.status)
            except BaseException as exc:  # pragma: no cover - failure path
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        self.assertEqual(errors, [])
        self.assertEqual(results, [200] * 40)


# --------------------------------------------------------------------------- #
# Deterministic seed behaviour
# --------------------------------------------------------------------------- #


class SeedDeterminismTests(ServerTestCase):
    def test_seeded_servers_are_identical(self) -> None:
        server_a, base_a = self.start_server(provider=None, seed=1234)
        server_b, base_b = self.start_server(provider=None, seed=1234)
        self.assertEqual(self.get(base_a, "/api/state").json["board"], self.get(base_b, "/api/state").json["board"])
        for base in (base_a, base_b):
            state = self.get(base, "/api/state").json
            self.assertEqual(state["seed"], 1234)
            self.post(base, "/api/move", {"action": state["legal_actions"][0]})
        self.assertEqual(self.get(base_a, "/api/state").json["board"], self.get(base_b, "/api/state").json["board"])
        # /api/new without a seed continues the deterministic master stream.
        new_a = self.post(base_a, "/api/new", {}).json
        new_b = self.post(base_b, "/api/new", {}).json
        self.assertEqual(new_a["board"], new_b["board"])
        self.assertNotEqual(new_a["seed"], 1234)
        self.assertEqual(new_a["seed"], new_b["seed"])
        new_a2 = self.post(base_a, "/api/new", {}).json
        new_b2 = self.post(base_b, "/api/new", {}).json
        self.assertEqual(new_a2["board"], new_b2["board"])
        self.assertNotEqual(new_a2["seed"], new_a["seed"])

    def test_unseeded_servers_are_random(self) -> None:
        server_a, base_a = self.start_server(provider=None, seed=None)
        server_b, base_b = self.start_server(provider=None, seed=None)
        boards = set()
        for base in (base_a, base_b):
            for _ in range(4):
                state = self.post(base, "/api/new", {}).json
                boards.add(json.dumps(state["board"]))
        self.assertGreater(len(boards), 4)
        self.assertIsNone(self.get(base_a, "/api/state").json["seed"])


# --------------------------------------------------------------------------- #
# Provider-enabled server (auto mode)
# --------------------------------------------------------------------------- #


class ProviderServerTests(ServerTestCase):
    def setUp(self) -> None:
        self.provider = MockPolicyProvider()
        self.server, self.base = self.start_server(provider=self.provider, seed=77)

    def test_health_reports_provider(self) -> None:
        data = self.get(self.base, "/api/health").json
        self.assertTrue(data["provider"])
        self.assertTrue(data["ok"])

    def test_models_and_auto_selection(self) -> None:
        res = self.get(self.base, "/api/models")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["available"])
        self.assertTrue(data["provider"])
        self.assertEqual([m["id"] for m in data["models"]], ["q_learning", "td_state", "td_afterstate"])
        self.assertEqual([m["name"] for m in data["models"]], ["Q-Learning", "TD-State", "TD-Afterstate"])
        self.assertEqual(data["selected"], "q_learning")
        for model in data["models"]:
            self.assertEqual(model["trained_games"], 500000)
            self.assertIn("algorithm", model)
            self.assertIn("win_rate", model)
            self.assertIn("mean_score", model)
            self.assertIsInstance(model["win_rate"], float)
        # Calling /api/models again keeps the same selection.
        self.assertEqual(self.get(self.base, "/api/models").json["selected"], "q_learning")

    def test_select_model(self) -> None:
        res = self.post(self.base, "/api/select-model", {"model": "td_afterstate"})
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertEqual(data["selected"], "td_afterstate")
        self.assertEqual(data["model"]["id"], "td_afterstate")
        self.assertEqual(data["model"]["name"], "TD-Afterstate")
        self.assertEqual(data["model"]["algorithm"], "TD(0) afterstate")
        self.assertEqual(len(data["models"]), 3)
        self.assertEqual(self.get(self.base, "/api/models").json["selected"], "td_afterstate")
        # model_id alias also accepted.
        res = self.post(self.base, "/api/select-model", {"model_id": "td_state"})
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["selected"], "td_state")

    def test_select_model_errors(self) -> None:
        res = self.post(self.base, "/api/select-model", {"model": "does_not_exist"})
        self.assertEqual(res.status, 404)
        data = res.json
        self.assertEqual(data["error"], "unknown_model")
        self.assertIsNone(data["selected"])
        self.assertEqual(len(data["models"]), 3)
        res = self.post(self.base, "/api/select-model", {})
        self.assertEqual(res.status, 400)
        self.assertEqual(res.json["error"], "invalid_model")
        res = self.post(self.base, "/api/select-model", {"model": "   "})
        self.assertEqual(res.status, 400)
        res = self.post(self.base, "/api/select-model", {"model": 7})
        self.assertEqual(res.status, 400)

    def test_auto_step(self) -> None:
        self.post(self.base, "/api/select-model", {"model": "td_afterstate"})
        before = self.get(self.base, "/api/state").json
        self.provider.calls.clear()
        res = self.post(self.base, "/api/auto/step")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["ok"])
        self.assertTrue(data["changed"])
        self.assertEqual(data["moves"], 1)
        self.assertIn(data["action"], before["legal_actions"])
        self.assertEqual(data["requested_action"], data["action"])
        self.assertFalse(data["fallback"])
        self.assertEqual(data["model_id"], "td_afterstate")
        self.assertEqual(data["model"]["id"], "td_afterstate")
        self.assertEqual(data["model"]["name"], "TD-Afterstate")
        self.assertEqual(len(data["models"]), 3)
        self.assertEqual(data["snapshot"]["board"], data["board"])
        self.assertEqual(data["outcome"]["action"], data["action"])
        self.assertEqual(self.provider.calls, ["td_afterstate"])
        self.assertEqual(self.get(self.base, "/api/state").json["board"], data["board"])

    def test_auto_step_auto_selects_first_model(self) -> None:
        # Fresh provider/server: selected starts None until models are resolved.
        provider = MockPolicyProvider()
        server, base = self.start_server(provider=provider, seed=11)
        # auto_step works even before GET /api/models (auto-selects first model).
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertEqual(data["model_id"], "q_learning")
        self.assertEqual(data["model"]["name"], "Q-Learning")
        self.assertEqual(self.get(base, "/api/models").json["selected"], "q_learning")

    def test_auto_step_can_be_repeated(self) -> None:
        for step in range(5):
            res = self.post(self.base, "/api/auto/step")
            self.assertEqual(res.status, 200, msg=f"step {step}: {res.text}")
            data = res.json
            self.assertEqual(data["moves"], step + 1)
            self.assertIsNotNone(data["new_tile"])
        state = self.get(self.base, "/api/state").json
        self.assertEqual(state["moves"], 5)

    def test_game_over_returns_409_and_does_not_call_provider(self) -> None:
        # Preload a terminal board.
        terminal = [
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 4, 2],
        ]
        game = Game2048.from_board(terminal, score=500, moves=100, seed=1)
        self.server.app.load_game(game)
        state = self.get(self.base, "/api/state").json
        self.assertTrue(state["over"])
        self.assertEqual(state["legal_actions"], [])
        self.provider.calls.clear()
        res = self.post(self.base, "/api/auto/step")
        self.assertEqual(res.status, 409)
        data = res.json
        self.assertEqual(data["error"], "game_over")
        self.assertTrue(data["snapshot"]["over"])
        self.assertEqual(self.provider.calls, [])
        # Manual moves on a finished game are harmless no-ops.
        res = self.post(self.base, "/api/move", {"action": "left"})
        self.assertEqual(res.status, 200)
        self.assertFalse(res.json["changed"])
        self.assertTrue(res.json["over"])

    def test_auto_play_until_game_over(self) -> None:
        # Drive the application directly for speed; also exercise HTTP for the last step.
        app = self.server.app
        app.select_model("q_learning")
        steps = 0
        over = False
        while steps < 2000:
            try:
                result = app.auto_step()
            except ApiError as exc:
                self.assertEqual(exc.status, 409)
                self.assertEqual(exc.code, "game_over")
                over = True
                break
            steps += 1
            self.assertTrue(result["changed"])
            if result["over"]:
                over = True
                break
        self.assertTrue(over, "auto play should reach a terminal state")
        self.assertGreater(steps, 10)
        state = self.get(self.base, "/api/state").json
        self.assertTrue(state["over"])
        self.assertEqual(state["moves"], steps)
        self.assertEqual(state["legal_actions"], [])
        # Auto step over HTTP now returns 409 game_over.
        calls_before = len(self.provider.calls)
        res = self.post(self.base, "/api/auto/step")
        self.assertEqual(res.status, 409)
        self.assertEqual(res.json["error"], "game_over")
        self.assertEqual(len(self.provider.calls), calls_before)
        # New game resets the board and auto play works again.
        new_state = self.post(self.base, "/api/new", {}).json
        self.assertFalse(new_state["over"])
        self.assertEqual(new_state["moves"], 0)
        res = self.post(self.base, "/api/auto/step")
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["moves"], 1)

    def test_win_flow_through_auto_step(self) -> None:
        class LeftProvider:
            def list_models(self):
                return [{"id": "lefty", "name": "Lefty", "algorithm": "test", "trained_games": 1}]

            def select_model(self, model_id):
                return {"id": model_id}

            def choose_action(self, game):
                return Action.LEFT

        server, base = self.start_server(provider=LeftProvider(), seed=5)
        game = Game2048.from_board(
            [[1024, 1024, 0, 0], [0] * 4, [0] * 4, [0] * 4], score=20000, moves=900, seed=5
        )
        server.app.load_game(game)
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["won"])
        self.assertTrue(data["won_now"])
        self.assertFalse(data["over"])
        self.assertEqual(data["max_tile"], 2048)
        self.assertEqual(data["score"], 22048)
        self.assertEqual(data["model"]["name"], "Lefty")
        # Playing on after the win: won_now is not raised again, game continues.
        res2 = self.post(base, "/api/auto/step")
        self.assertEqual(res2.status, 200)
        self.assertTrue(res2.json["won"])
        self.assertFalse(res2.json["won_now"])
        self.assertEqual(res2.json["moves"], 902)

    def test_new_game_keeps_model_selection(self) -> None:
        self.post(self.base, "/api/select-model", {"model": "td_state"})
        self.post(self.base, "/api/new", {})
        self.assertEqual(self.get(self.base, "/api/models").json["selected"], "td_state")
        res = self.post(self.base, "/api/auto/step")
        self.assertEqual(res.json["model_id"], "td_state")


# --------------------------------------------------------------------------- #
# Robustness against misbehaving providers
# --------------------------------------------------------------------------- #


class _BaseProvider:
    def list_models(self):
        return [{"id": "m1", "name": "Model 1", "algorithm": "test", "trained_games": 10}]

    def select_model(self, model_id):
        return {"id": model_id, "name": "Model 1", "algorithm": "test", "trained_games": 10}

    def choose_action(self, game):
        return game.legal_actions()[0]


class ProviderRobustnessTests(ServerTestCase):
    def test_provider_validation(self) -> None:
        with self.assertRaises(TypeError):
            create_app(provider=object(), port=0, quiet=True)
        with self.assertRaises(TypeError):
            GameApplication(provider=object())
        self.assertTrue(isinstance(MockPolicyProvider(), PolicyProvider))
        self.assertFalse(isinstance(object(), PolicyProvider))
        app = GameApplication()
        app.set_provider(MockPolicyProvider())
        self.assertTrue(app.has_provider)
        self.assertTrue(app.models_payload()["available"])
        app.set_provider(None)
        self.assertFalse(app.has_provider)
        self.assertFalse(app.models_payload()["available"])
        self.assertIsNone(app.selected_model_id)

    def test_list_models_failure_is_friendly(self) -> None:
        class BadList(_BaseProvider):
            def list_models(self):
                raise RuntimeError("checkpoint directory missing")

        server, base = self.start_server(provider=BadList())
        res = self.get(base, "/api/models")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["provider"])
        self.assertFalse(data["available"])
        self.assertEqual(data["models"], [])
        self.assertIsNone(data["selected"])
        self.assertIn("checkpoint directory missing", data["error"])
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 500)
        self.assertEqual(res.json["error"], "provider_error")
        self.assertIn("checkpoint directory missing", res.json["message"])
        # Manual play still works.
        state = self.get(base, "/api/state").json
        res = self.post(base, "/api/move", {"action": state["legal_actions"][0]})
        self.assertEqual(res.status, 200)

    def test_empty_model_list(self) -> None:
        class EmptyList(_BaseProvider):
            def list_models(self):
                return []

        server, base = self.start_server(provider=EmptyList())
        res = self.get(base, "/api/models")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertFalse(data["available"])
        self.assertEqual(data["models"], [])
        self.assertIn("no models", data["message"].lower())
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 409)
        self.assertEqual(res.json["error"], "no_models")

    def test_select_model_failure(self) -> None:
        class BadSelect(_BaseProvider):
            def select_model(self, model_id):
                raise RuntimeError("weights not found")

        server, base = self.start_server(provider=BadSelect())
        res = self.get(base, "/api/models")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["available"])
        self.assertEqual(len(data["models"]), 1)
        self.assertIsNone(data["selected"])
        self.assertIn("weights not found", data["warning"])
        res = self.post(base, "/api/select-model", {"model": "m1"})
        self.assertEqual(res.status, 500)
        self.assertEqual(res.json["error"], "provider_error")
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 500)
        self.assertEqual(res.json["error"], "provider_error")
        self.assertEqual(self.get(base, "/api/state").json["moves"], 0)

    def test_choose_action_exception(self) -> None:
        class BadAction(_BaseProvider):
            def choose_action(self, game):
                raise ValueError("no legal actions available: the game is over")

        server, base = self.start_server(provider=BadAction(), seed=3)
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 500)
        data = res.json
        self.assertEqual(data["error"], "provider_error")
        self.assertIn("no legal actions", data["message"])
        # No partial mutation: state is untouched and manual play still works.
        state = self.get(base, "/api/state").json
        self.assertEqual(state["moves"], 0)
        self.assertEqual(state["score"], 0)
        res = self.post(base, "/api/move", {"action": state["legal_actions"][0]})
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["moves"], 1)

    def test_choose_action_invalid_return_values(self) -> None:
        class ReturnsNone(_BaseProvider):
            def choose_action(self, game):
                return None

        class ReturnsJunk(_BaseProvider):
            def choose_action(self, game):
                return "north"

        class ReturnsBool(_BaseProvider):
            def choose_action(self, game):
                return True

        for provider_cls in (ReturnsNone, ReturnsJunk, ReturnsBool):
            with self.subTest(provider=provider_cls.__name__):
                server, base = self.start_server(provider=provider_cls(), seed=3)
                res = self.post(base, "/api/auto/step")
                self.assertEqual(res.status, 500)
                self.assertEqual(res.json["error"], "provider_error")
                self.assertIn("invalid action", res.json["message"])
                self.assertEqual(self.get(base, "/api/state").json["moves"], 0)

    def test_illegal_action_falls_back_to_first_legal(self) -> None:
        class AlwaysLeft(_BaseProvider):
            def choose_action(self, game):
                return Action.LEFT

        server, base = self.start_server(provider=AlwaysLeft(), seed=3)
        # Row 0 packed left: LEFT is illegal; UP/RIGHT/DOWN are legal.
        game = Game2048.from_board([[2, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4], seed=3)
        server.app.load_game(game)
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 200)
        data = res.json
        self.assertTrue(data["fallback"])
        self.assertEqual(data["requested_action"], "left")
        # Legal actions here are [down] (up/left/right are no-ops on a full top row),
        # so the server falls back to the first legal action in enum order.
        self.assertEqual(data["action"], "down")
        self.assertEqual(data["moves"], 1)
        self.assertTrue(data["changed"])
        ref = Game2048.from_board([[2, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4], seed=3)
        expected = ref.move(Action.DOWN)
        self.assertEqual(data["board"], expected.board.grid)

    def test_provider_mutation_of_game_copy_cannot_corrupt_state(self) -> None:
        class Mutating(_BaseProvider):
            def choose_action(self, game):
                action = game.legal_actions()[0]
                game.board.grid = [[0] * 4 for _ in range(4)]
                game.score = 999999
                game.over = True
                return action

        server, base = self.start_server(provider=Mutating(), seed=8)
        grid = [[2, 2, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        game = Game2048.from_board(grid, score=10, moves=2, seed=8)
        server.app.load_game(game)
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 200)
        data = res.json
        ref = Game2048.from_board(grid, score=10, moves=2, seed=8)
        expected = ref.move(ref.legal_actions()[0])
        self.assertEqual(data["board"], expected.board.grid)
        self.assertEqual(data["score"], expected.score)
        self.assertEqual(data["moves"], 3)
        self.assertFalse(data["over"])
        state = self.get(base, "/api/state").json
        self.assertEqual(state["board"], expected.board.grid)
        self.assertEqual(state["score"], expected.score)
        self.assertEqual(state["moves"], 3)
        self.assertFalse(state["over"])

    def test_provider_returning_int_and_str_actions(self) -> None:
        class IntProvider(_BaseProvider):
            def choose_action(self, game):
                return 0  # Action.UP code

        class StrProvider(_BaseProvider):
            def choose_action(self, game):
                return "down"

        # Tile in the middle row: UP, RIGHT and DOWN are legal; LEFT is not.
        grid = [[0, 0, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]]
        server, base = self.start_server(provider=IntProvider(), seed=4)
        server.app.load_game(Game2048.from_board(grid, seed=4))
        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["action"], "up")
        server2, base2 = self.start_server(provider=StrProvider(), seed=4)
        server2.app.load_game(Game2048.from_board(grid, seed=4))
        res = self.post(base2, "/api/auto/step")
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["action"], "down")

    def test_provider_metadata_extras_are_preserved(self) -> None:
        class RichProvider(_BaseProvider):
            def list_models(self):
                return [
                    {
                        "id": "td_afterstate",
                        "name": "TD-Afterstate",
                        "algorithm": "TD(0) afterstate",
                        "trained_games": 500000,
                        "win_rate": 0.934,
                        "mean_score": 18374.5,
                        "cpu_time_s": 1234.5,
                        "note": "checkpoint v3",
                    }
                ]

            def select_model(self, model_id):
                return {"id": model_id, "win_rate": 0.94}

        server, base = self.start_server(provider=RichProvider())
        data = self.get(base, "/api/models").json
        model = data["models"][0]
        self.assertEqual(data["selected"], "td_afterstate")
        self.assertEqual(model["win_rate"], 0.94)
        self.assertEqual(model["mean_score"], 18374.5)
        self.assertEqual(model["cpu_time_s"], 1234.5)
        self.assertEqual(model["note"], "checkpoint v3")



# --------------------------------------------------------------------------- #
# Per-model availability (unified provider: missing / failed checkpoints)
# --------------------------------------------------------------------------- #


class _AvailabilityProvider:
    """Fake provider whose descriptors may carry ``available`` / ``error``."""

    def __init__(self, models: list[dict[str, Any]]) -> None:
        self.models = [dict(model) for model in models]
        self.selected_calls: list[str] = []
        self.selected: str | None = None

    def list_models(self):
        return [dict(model) for model in self.models]

    def select_model(self, model_id: str):
        self.selected_calls.append(model_id)
        for model in self.models:
            if model["id"] == model_id:
                if model.get("available", True) is False:
                    raise RuntimeError(f"model {model_id!r} is unavailable")
                self.selected = model_id
                return dict(model)
        raise KeyError(model_id)

    def choose_action(self, game):
        return game.legal_actions()[0]


class ModelAvailabilityTests(ServerTestCase):
    def test_auto_selection_skips_unavailable_models(self) -> None:
        provider = _AvailabilityProvider([
            {
                "id": "broken",
                "name": "Broken",
                "group": "Reproduce (2014)",
                "group_order": 0,
                "available": False,
                "error": "checkpoint missing: broken.npz",
            },
            {"id": "ready", "name": "Ready", "group": "Deep RL", "group_order": 1},
            {"id": "later", "name": "Later", "group": "Deep RL", "group_order": 1},
        ])
        server, base = self.start_server(provider=provider, seed=7)
        data = self.get(base, "/api/models").json
        self.assertTrue(data["available"])
        self.assertEqual([m["id"] for m in data["models"]], ["broken", "ready", "later"])
        self.assertEqual(data["selected"], "ready")
        self.assertEqual(provider.selected_calls, ["ready"])
        # The optional fields are preserved untouched for the UI.
        self.assertIs(data["models"][0]["available"], False)
        self.assertEqual(data["models"][0]["error"], "checkpoint missing: broken.npz")
        self.assertEqual(data["models"][0]["group"], "Reproduce (2014)")
        self.assertEqual(data["models"][0]["group_order"], 0)
        self.assertNotIn("available", data["models"][1])
        # A second poll keeps the same selection (no repeated select_model call).
        self.assertEqual(self.get(base, "/api/models").json["selected"], "ready")
        self.assertEqual(provider.selected_calls, ["ready"])

    def test_all_unavailable_models_stay_listed_with_warning(self) -> None:
        provider = _AvailabilityProvider([
            {
                "id": "broken1",
                "name": "Broken 1",
                "available": False,
                "error": "checkpoint missing: a.npz",
            },
            {
                "id": "broken2",
                "name": "Broken 2",
                "available": False,
                "error": "load failed: corrupt file",
            },
        ])
        server, base = self.start_server(provider=provider, seed=7)
        res = self.get(base, "/api/models")
        self.assertEqual(res.status, 200)
        data = res.json
        # available stays True so the UI renders the unavailable cards + reasons.
        self.assertTrue(data["available"])
        self.assertTrue(data["provider"])
        self.assertEqual([m["id"] for m in data["models"]], ["broken1", "broken2"])
        self.assertEqual(data["models"][1]["error"], "load failed: corrupt file")
        self.assertIsNone(data["selected"])
        self.assertIn("no available models", data["warning"].lower())
        self.assertEqual(provider.selected_calls, [])

        res = self.post(base, "/api/select-model", {"model": "broken1"})
        self.assertEqual(res.status, 409)
        self.assertEqual(res.json["error"], "model_unavailable")
        self.assertIn("checkpoint missing: a.npz", res.json["message"])
        self.assertIsNone(res.json["selected"])

        res = self.post(base, "/api/auto/step")
        self.assertEqual(res.status, 409)
        self.assertEqual(res.json["error"], "no_models")
        self.assertIn("no available models", res.json["message"].lower())
        self.assertIn("snapshot", res.json)
        self.assertEqual(provider.selected_calls, [])

        # Manual play is unaffected by unavailable models.
        state = self.get(base, "/api/state").json
        res = self.post(base, "/api/move", {"action": state["legal_actions"][0]})
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["moves"], 1)

    def test_stale_selection_of_newly_unavailable_model_is_replaced(self) -> None:
        provider = _AvailabilityProvider([
            {"id": "a", "name": "A"},
            {"id": "b", "name": "B"},
        ])
        server, base = self.start_server(provider=provider, seed=7)
        self.assertEqual(self.get(base, "/api/models").json["selected"], "a")
        provider.models[0]["available"] = False
        provider.models[0]["error"] = "checkpoint deleted"
        data = self.get(base, "/api/models").json
        self.assertTrue(data["available"])
        self.assertEqual(data["selected"], "b")
        self.assertEqual(provider.selected_calls, ["a", "b"])
        # Once the replacement also becomes unavailable: no silent fallback.
        provider.models[1]["available"] = False
        data = self.get(base, "/api/models").json
        self.assertTrue(data["available"])
        self.assertIsNone(data["selected"])
        self.assertIn("no available models", data["warning"].lower())
        self.assertEqual(provider.selected_calls, ["a", "b"])


# --------------------------------------------------------------------------- #
# GameApplication direct API + load_game utility
# --------------------------------------------------------------------------- #


class GameApplicationTests(unittest.TestCase):
    def test_direct_application_without_http(self) -> None:
        app = GameApplication(seed=99, quiet=True)
        self.assertTrue(app.state_payload()["ok"])
        self.assertEqual(app.state_payload()["seed"], 99)
        self.assertFalse(app.models_payload()["available"])
        self.assertFalse(app.health_payload()["provider"])
        state = app.state_payload()
        result = app.move(state["legal_actions"][0])
        self.assertTrue(result["changed"])
        self.assertEqual(result["moves"], 1)

    def test_move_missing_or_invalid_action_raises_api_error(self) -> None:
        app = GameApplication(seed=1, quiet=True)
        with self.assertRaises(ApiError) as ctx:
            app.move(None)
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_action")
        with self.assertRaises(ApiError) as ctx:
            app.move("diagonal")
        self.assertEqual(ctx.exception.code, "invalid_action")
        self.assertEqual(app.state_payload()["moves"], 0)

    def test_snapshot_returns_copies(self) -> None:
        app = GameApplication(seed=5, quiet=True)
        snap = app.snapshot()
        original = [row[:] for row in snap["board"]]
        snap["board"][0][0] = 4096
        snap["tile_ids"][0][0] = 9999
        self.assertEqual(app.snapshot()["board"], original)
        self.assertNotEqual(app.snapshot()["tile_ids"][0][0], 9999)

    def test_load_game_and_over_detection(self) -> None:
        app = GameApplication(quiet=True)
        terminal = [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]
        snap = app.load_game(Game2048.from_board(terminal, score=300, moves=88, seed=1))
        self.assertTrue(snap["over"])
        self.assertEqual(snap["score"], 300)
        self.assertEqual(snap["moves"], 88)
        with self.assertRaises(ApiError) as ctx:
            app.auto_step()
        self.assertEqual(ctx.exception.code, "game_over")
        # Loading a playable board clears over.
        snap = app.load_game(Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=2))
        self.assertFalse(snap["over"])
        self.assertFalse(snap["won"])
        self.assertEqual(snap["moves"], 0)
        with self.assertRaises(TypeError):
            app.load_game("not a game")  # type: ignore[arg-type]

    def test_new_game_with_seed_reproducible(self) -> None:
        app = GameApplication(quiet=True)
        a = app.new_game(seed=31415)
        b = app.new_game(seed=31415)
        self.assertEqual(a["board"], b["board"])
        self.assertEqual(a["tile_ids"], b["tile_ids"])
        self.assertGreater(b["game_id"], a["game_id"])
        # Explicit seed restarts the deterministic sequence for the next game.
        self.assertNotEqual(app.new_game(seed=1)["board"], app.new_game(seed=2)["board"])

    def test_seeded_new_game_without_seed_is_deterministic(self) -> None:
        app_a = GameApplication(seed=4321, quiet=True)
        app_b = GameApplication(seed=4321, quiet=True)
        for _ in range(3):
            self.assertEqual(app_a.new_game()["board"], app_b.new_game()["board"])

    def test_empty_static_dir_health_reports_missing_ui(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            app = GameApplication(static_dir=empty, quiet=True)
            self.assertFalse(app.health_payload()["static_ok"])


# --------------------------------------------------------------------------- #
# CLI: GAME/run.py (standalone, no provider)
# --------------------------------------------------------------------------- #


def _read_line_with_timeout(proc: subprocess.Popen[str], timeout: float) -> str:
    """Read one stdout line from ``proc`` with a timeout (Windows-safe)."""
    lines: "queue.Queue[str | None]" = queue.Queue()

    def reader() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out waiting for server output")
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError("timed out waiting for server output") from exc
        if line is None:
            raise RuntimeError("server process exited before printing a URL")
        match = None
        for token in line.split():
            if token.startswith("http://"):
                match = token
                break
        if match:
            return match


class CliTests(unittest.TestCase):
    def test_run_py_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--host", "--port", "--open-browser", "--seed", "--quiet"):
            self.assertIn(flag, proc.stdout)

    def test_module_form_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "GAME.run", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--port", proc.stdout)

    def test_run_py_serves_manual_ui_from_foreign_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as foreign_cwd:
            proc = subprocess.Popen(
                [sys.executable, str(RUN_PY), "--port", "0", "--seed", "7", "--quiet"],
                cwd=foreign_cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                url = _read_line_with_timeout(proc, timeout=30)
                self.assertRegex(url, r"^http://127\.0\.0\.1:\d+/$")
                base = url.rstrip("/")
                health = ServerTestCase.request(base, "GET", "/api/health")
                self.assertEqual(health.status, 200)
                self.assertFalse(health.json["provider"])
                state = ServerTestCase.request(base, "GET", "/api/state")
                self.assertEqual(state.status, 200)
                self.assertEqual(state.json["seed"], 7)
                ref = Game2048(seed=7)
                self.assertEqual(state.json["board"], ref.board.grid)
                models = ServerTestCase.request(base, "GET", "/api/models")
                self.assertFalse(models.json["available"])
                # Static UI is served from GAME/static (present in the repo).
                page = ServerTestCase.request(base, "GET", "/")
                self.assertEqual(page.status, 200)
                self.assertIn("text/html", page.headers["Content-Type"])
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:  # pragma: no cover
                    proc.kill()
                    proc.wait(timeout=10)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

    def test_run_py_reports_port_in_use(self) -> None:
        import socket

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            busy_port = sock.getsockname()[1]
            proc = subprocess.run(
                [sys.executable, str(RUN_PY), "--port", str(busy_port), "--quiet"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("cannot listen", proc.stderr.lower())
        finally:
            sock.close()


# --------------------------------------------------------------------------- #
# Real static assets (only when the frontend has been built)
# --------------------------------------------------------------------------- #


class RealStaticAssetTests(ServerTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.real_static = ROOT / "GAME" / "static"
        cls.has_frontend = (cls.real_static / "index.html").is_file()

    def setUp(self) -> None:
        if not self.has_frontend:
            self.skipTest("GAME/static/index.html not built yet")
        self.server, self.base = self.start_server(provider=None, static_dir=self.real_static, seed=1)

    def test_index_and_assets_served(self) -> None:
        res = self.get(self.base, "/")
        self.assertEqual(res.status, 200)
        self.assertIn("text/html", res.headers["Content-Type"])
        self.assertIn("2048", res.text)
        for asset in ("/css/style.css", "/js/app.js"):
            res = self.get(self.base, asset)
            self.assertEqual(res.status, 200, msg=asset)
            self.assertGreater(len(res.body), 100, msg=asset)
        health = self.get(self.base, "/api/health").json
        self.assertTrue(health["static_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
