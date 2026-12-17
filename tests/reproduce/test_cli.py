"""End-to-end CLI tests for the 2048 RL entry points.

The fast tests (help output and error handling) always run.  The heavier smoke
tests spawn ``main/train.py``, ``main/evaluate.py`` and ``main/reproduce.py``
as subprocesses in temporary directories and are skipped when ``CLI_QUICK=1``
(see ``bash scripts/test.sh --quick``).  The real ``outputs/`` tree is never
modified: every checkpoint, log, JSON and CSV goes to the OS temp directory.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.reproduce import config
from src.reproduce.training import campaign

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
TRAIN_SCRIPT = PROJECT_ROOT / "main" / "train.py"
EVALUATE_SCRIPT = PROJECT_ROOT / "main" / "evaluate.py"
REPRODUCE_SCRIPT = PROJECT_ROOT / "main" / "reproduce.py"
PLAY_SCRIPT = PROJECT_ROOT / "main" / "play.py"
QUICK = os.environ.get("CLI_QUICK", "").strip().lower() in {"1", "true", "yes", "on"}
QUICK_REASON = "CLI_QUICK=1: slow subprocess smoke tests are skipped"
TRAIN_CSV_HEADER = [
    "trained_games",
    "win_rate",
    "mean_score",
    "std_score",
    "max_tile",
    "eval_games",
    "cpu_time_seconds",
]
CURVE_CSV_HEADER = [
    "algorithm",
    "trained_games",
    "eval_games",
    "n_runs",
    "win_rate_mean",
    "win_rate_std",
    "win_rate_ci_half",
    "score_mean",
    "score_std",
    "score_ci_half",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_cli(script: Path, *args: object, timeout: float = 240.0) -> subprocess.CompletedProcess:
    """Run one entry-point script in a subprocess from the project root."""
    command = [PYTHON, str(script), *(str(arg) for arg in args)]
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if row]
    return rows[0], rows[1:]


def _assert_power_of_two(test: unittest.TestCase, value: int) -> None:
    test.assertGreaterEqual(int(value), 16)
    test.assertEqual(int(value) & (int(value) - 1), 0, msg=f"max_tile {value} is not a power of two")


# ===========================================================================
# 1. Help texts and error handling (fast, always run)
# ===========================================================================
class HelpAndErrorTests(unittest.TestCase):
    """Argument parsing, help output and clean failures."""

    def test_train_help(self) -> None:
        completed = run_cli(TRAIN_SCRIPT, "--help", timeout=60)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        for needle in ("--algorithm", "--games", "--eval-interval", "--curve-eval-games", "--final-eval-games", "--checkpoint-dir", "--log-dir", "td-afterstate"):
            self.assertIn(needle, completed.stdout)

    def test_evaluate_help(self) -> None:
        completed = run_cli(EVALUATE_SCRIPT, "--help", timeout=60)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        for needle in ("--checkpoint", "--algorithm", "--all", "--games", "--backend", "--json", "--list"):
            self.assertIn(needle, completed.stdout)
        self.assertIn("python", completed.stdout)

    def test_play_help(self) -> None:
        completed = run_cli(PLAY_SCRIPT, "--help", timeout=60)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        for needle in ("--host", "--port", "--open-browser", "--checkpoint-dir", "--provider", "--no-models"):
            self.assertIn(needle, completed.stdout)

    def test_play_provider_errors(self) -> None:
        # Malformed --provider spec: clean error, no traceback.
        completed = run_cli(PLAY_SCRIPT, "--provider", "bad-spec", "--port", "0", timeout=60)
        self.assertEqual(completed.returncode, 1)
        self.assertIn("--provider must look like", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        # --no-models and --provider are mutually exclusive.
        completed = run_cli(PLAY_SCRIPT, "--no-models", "--provider", "x:y", timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("mutually exclusive", completed.stderr)

    def test_play_custom_provider_hook(self) -> None:
        """--provider loads a user PolicyProvider (callable or object) from module:attr."""
        import importlib.util

        tmp = Path(tempfile.mkdtemp(prefix="rl2048_provider_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "my_provider.py").write_text(
            "class Provider:\n"
            "    def list_models(self):\n"
            "        return [{'id': 'my-model', 'name': 'My Model'}]\n"
            "    def select_model(self, model_id):\n"
            "        return self.list_models()[0]\n"
            "    def choose_action(self, game):\n"
            "        return game.board.legal_actions()[0]\n"
            "class ObjectProvider(Provider):\n"
            "    pass\n"
            "def create_provider():\n"
            "    return Provider()\n"
            "object_provider = ObjectProvider()\n"
            "class NotAProvider:\n"
            "    pass\n"
            "not_a_provider = NotAProvider()\n",
            encoding="utf-8",
        )
        spec = importlib.util.spec_from_file_location("_rl2048_play_cli_test", PLAY_SCRIPT)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(tmp))
        self.addCleanup(lambda: sys.path.remove(str(tmp)) if str(tmp) in sys.path else None)
        try:
            spec.loader.exec_module(module)
            provider = module._load_provider("my_provider:create_provider")
            self.assertEqual([m["id"] for m in provider.list_models()], ["my-model"])
            self.assertEqual(provider.select_model("my-model")["name"], "My Model")
            provider_obj = module._load_provider("my_provider:object_provider")
            self.assertEqual(provider_obj.list_models()[0]["id"], "my-model")
            with self.assertRaises(ValueError):
                module._load_provider("my_provider:create_provider_nonexistent")
            with self.assertRaises(TypeError):
                module._load_provider("my_provider:not_a_provider")
        finally:
            sys.modules.pop("my_provider", None)

    def test_reproduce_help(self) -> None:
        completed = run_cli(REPRODUCE_SCRIPT, "--help", timeout=60)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        for needle in ("--runs", "--workers", "--games", "--eval-interval", "--curve-eval-games", "--final-eval-games", "--checkpoint-dir", "--log-dir", "--skip-training", "--dry-run"):
            self.assertIn(needle, completed.stdout)

    def test_unknown_algorithm_is_rejected(self) -> None:
        completed = run_cli(TRAIN_SCRIPT, "--algorithm", "not-a-method", "--games", 5, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("invalid choice", completed.stderr)
        self.assertIn("not-a-method", completed.stderr)
        completed = run_cli(EVALUATE_SCRIPT, "--algorithm", "not-a-method", "--games", 1, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("invalid choice", completed.stderr)
        completed = run_cli(REPRODUCE_SCRIPT, "--algorithms", "not-a-method", timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("invalid choice", completed.stderr)

    def test_missing_checkpoint_fails_cleanly(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="rl2048_cli_missing_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        missing = tmp / "does-not-exist.npz"
        completed = run_cli(EVALUATE_SCRIPT, "--checkpoint", missing, "--games", 1, timeout=60)
        self.assertEqual(completed.returncode, 1)
        self.assertIn("checkpoint not found", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        self.assertEqual(completed.stdout.strip(), "")
        # A missing .npz suffix is tolerated by the loader and reported the same way.
        completed = run_cli(EVALUATE_SCRIPT, "--checkpoint", tmp / "also-missing", "--games", 1, timeout=60)
        self.assertEqual(completed.returncode, 1)
        self.assertIn("checkpoint not found", completed.stderr)

    def test_evaluate_argument_validation(self) -> None:
        completed = run_cli(EVALUATE_SCRIPT, "--games", 1, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("specify --checkpoint, --algorithm or --all", completed.stderr)
        completed = run_cli(EVALUATE_SCRIPT, "--all", "--checkpoint", "x.npz", "--games", 1, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("cannot be combined", completed.stderr)
        completed = run_cli(EVALUATE_SCRIPT, "--checkpoint", "x.npz", "--games", 0, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--games must be positive", completed.stderr)
        completed = run_cli(EVALUATE_SCRIPT, "--checkpoint", "x.npz", "--games", 1, "--backend", "bogus", timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("invalid choice", completed.stderr)

    def test_train_argument_validation(self) -> None:
        completed = run_cli(TRAIN_SCRIPT, "--games", 0, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--games must be positive", completed.stderr)
        completed = run_cli(TRAIN_SCRIPT, "--games", 10, "--eval-interval", 0, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--eval-interval must be positive", completed.stderr)
        completed = run_cli(TRAIN_SCRIPT, "--games", 10, "--curve-eval-games", 0, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("evaluation game counts must be positive", completed.stderr)
        completed = run_cli(TRAIN_SCRIPT, "--games", 10, "--alpha", 0, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--alpha must be positive", completed.stderr)

    def test_evaluate_list_is_read_only(self) -> None:
        # Lists the promoted checkpoints if present; otherwise prints a hint.
        completed = run_cli(EVALUATE_SCRIPT, "--list", timeout=60)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        self.assertTrue(
            "Q-Learning" in completed.stdout or "no promoted checkpoints found" in completed.stdout,
            msg=completed.stdout,
        )


# ===========================================================================
# 2. Tiny training run + evaluation backends
# ===========================================================================
@unittest.skipIf(QUICK, QUICK_REASON)
class TinyTrainAndEvaluateTests(unittest.TestCase):
    """Smoke-tests main/train.py and main/evaluate.py on a 300-game run."""

    ALGORITHM = "td-afterstate"
    GAMES = 300
    EVAL_INTERVAL = 150
    CURVE_EVAL_GAMES = 5
    FINAL_EVAL_GAMES = 10

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rl2048_cli_train_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.checkpoint_dir = cls.tmp / "checkpoints"
        cls.log_dir = cls.tmp / "logs"
        cls.train = run_cli(
            TRAIN_SCRIPT,
            "--algorithm", cls.ALGORITHM,
            "--games", cls.GAMES,
            "--eval-interval", cls.EVAL_INTERVAL,
            "--curve-eval-games", cls.CURVE_EVAL_GAMES,
            "--final-eval-games", cls.FINAL_EVAL_GAMES,
            "--checkpoint-dir", cls.checkpoint_dir,
            "--log-dir", cls.log_dir,
            timeout=240,
        )
        cls.final_checkpoint = cls.checkpoint_dir / "cache" / f"{cls.ALGORITHM}_run00_final.npz"
        cls.latest_checkpoint = cls.checkpoint_dir / "cache" / f"{cls.ALGORITHM}_run00_latest.npz"
        cls.csv_path = cls.log_dir / f"{cls.ALGORITHM}_run00.csv"
        cls.json_path = cls.log_dir / f"{cls.ALGORITHM}_run00.json"

    def test_train_exits_zero_and_prints_summary(self) -> None:
        self.assertEqual(self.train.returncode, 0, msg=self.train.stdout + "\n" + self.train.stderr)
        self.assertIn("Training complete: td-afterstate", self.train.stdout)
        self.assertIn("trained games : 300", self.train.stdout)
        self.assertIn(f"({self.FINAL_EVAL_GAMES} eval games)", self.train.stdout)
        self.assertIn("checkpoint", self.train.stdout)
        self.assertIn("winning rate", self.train.stdout)
        self.assertNotIn("Traceback", self.train.stderr)

    def test_train_writes_cache_checkpoints_and_logs(self) -> None:
        self.assertTrue(self.final_checkpoint.exists(), msg=str(self.final_checkpoint))
        self.assertTrue(self.latest_checkpoint.exists(), msg=str(self.latest_checkpoint))
        self.assertTrue(self.csv_path.exists())
        self.assertTrue(self.json_path.exists())

        # CSV: exact header, one row per evaluation point (150 and 300 games).
        header, rows = _read_csv(self.csv_path)
        self.assertEqual(header, TRAIN_CSV_HEADER)
        self.assertEqual(len(rows), 2)
        self.assertEqual([int(row[0]) for row in rows], [150, 300])
        self.assertEqual([int(row[5]) for row in rows], [self.CURVE_EVAL_GAMES, self.FINAL_EVAL_GAMES])
        for row in rows:
            win_rate = float(row[1])
            self.assertGreaterEqual(win_rate, 0.0)
            self.assertLessEqual(win_rate, 1.0)
            self.assertGreater(float(row[2]), 0.0)
            self.assertGreaterEqual(float(row[3]), 0.0)
            _assert_power_of_two(self, int(row[4]))
            self.assertGreaterEqual(float(row[6]), 0.0)
        # The final evaluation on only 10 games must be a multiple of 0.1.
        self.assertAlmostEqual(float(rows[-1][1]) * self.FINAL_EVAL_GAMES, round(float(rows[-1][1]) * self.FINAL_EVAL_GAMES), places=6)

        # JSON: completed run with matching final metrics and paths.
        data = _read_json(self.json_path)
        self.assertEqual(data["algorithm"], self.ALGORITHM)
        self.assertEqual(data["run"], 0)
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["trained_games"], self.GAMES)
        self.assertEqual(data["config"]["games"], self.GAMES)
        self.assertAlmostEqual(data["config"]["alpha"], config.ALPHA, places=12)
        self.assertAlmostEqual(data["config"]["epsilon"], config.EPSILON, places=12)
        self.assertEqual(data["config"]["eval_interval"], self.EVAL_INTERVAL)
        self.assertEqual(data["config"]["curve_eval_games"], self.CURVE_EVAL_GAMES)
        self.assertEqual(data["config"]["final_eval_games"], self.FINAL_EVAL_GAMES)
        self.assertEqual(len(data["evaluations"]), 2)
        self.assertEqual([row["trained_games"] for row in data["evaluations"]], [150, 300])
        final = data["final"]
        self.assertEqual(final["trained_games"], self.GAMES)
        self.assertEqual(final["eval_games"], self.FINAL_EVAL_GAMES)
        self.assertAlmostEqual(final["win_rate"], float(rows[-1][1]), places=12)
        self.assertAlmostEqual(final["mean_score"], float(rows[-1][2]), places=6)
        self.assertEqual(Path(data["extra"]["checkpoint_final"]), self.final_checkpoint)
        self.assertTrue(self.final_checkpoint.exists())

        # Checkpoint format: loadable, correct shape and metadata.
        from src.reproduce.models.serialization import load_checkpoint, read_checkpoint_metadata

        value_fn, metadata = load_checkpoint(self.final_checkpoint)
        self.assertEqual(value_fn.weights.shape, (config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        self.assertEqual(metadata["algorithm"], self.ALGORITHM)
        self.assertEqual(metadata["run"], 0)
        self.assertEqual(metadata["trained_games"], self.GAMES)
        self.assertEqual(metadata["eval_games"], self.FINAL_EVAL_GAMES)
        self.assertAlmostEqual(metadata["alpha"], config.ALPHA, places=12)
        self.assertEqual(metadata["seed"], config.run_seed(0))
        self.assertAlmostEqual(metadata["win_rate"], final["win_rate"], places=12)
        self.assertAlmostEqual(metadata["mean_score"], final["mean_score"], places=6)
        self.assertEqual(read_checkpoint_metadata(self.latest_checkpoint)["status"], "completed")

    def test_evaluate_numba_on_checkpoint(self) -> None:
        output = self.tmp / "eval_numba.json"
        completed = run_cli(EVALUATE_SCRIPT, "--checkpoint", self.final_checkpoint, "--games", 10, "--json", output, timeout=120)
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + completed.stderr)
        self.assertIn("TD-Afterstate", completed.stdout)
        self.assertIn("Winning rate", completed.stdout)
        self.assertIn("results saved", completed.stdout)
        payload = _read_json(output)
        self.assertEqual(payload["backend"], "numba")
        self.assertEqual(len(payload["results"]), 1)
        result = payload["results"][0]
        self.assertEqual(result["algorithm"], "td-afterstate")
        self.assertEqual(result["label"], "TD-Afterstate")
        self.assertEqual(result["backend"], "numba")
        self.assertEqual(result["games"], 10)
        # Default eval seed: checkpoint seed + EVAL_SEED_OFFSET.
        self.assertEqual(result["seed"], config.run_seed(0) + config.EVAL_SEED_OFFSET)
        self.assertGreaterEqual(result["win_rate"], 0.0)
        self.assertLessEqual(result["win_rate"], 1.0)
        self.assertAlmostEqual(result["win_rate"] * 10, round(result["win_rate"] * 10), places=6)
        self.assertGreater(result["mean_score"], 0.0)
        self.assertGreaterEqual(result["std_score"], 0.0)
        self.assertGreaterEqual(result["max_tile"], 16)
        self.assertGreater(result["mean_moves"], 10.0)
        self.assertGreaterEqual(result["elapsed_seconds"], 0.0)

    def test_evaluate_python_backend_cross_check(self) -> None:
        python_json = self.tmp / "eval_python.json"
        seed = 12345
        completed = run_cli(
            EVALUATE_SCRIPT,
            "--checkpoint", self.final_checkpoint,
            "--games", 3,
            "--seed", seed,
            "--backend", "python",
            "--json", python_json,
            timeout=180,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + completed.stderr)
        self.assertIn("TD-Afterstate", completed.stdout)
        python_payload = _read_json(python_json)
        self.assertEqual(python_payload["backend"], "python")
        python_result = python_payload["results"][0]
        self.assertEqual(python_result["algorithm"], "td-afterstate")
        self.assertEqual(python_result["backend"], "python")
        self.assertEqual(python_result["games"], 3)
        self.assertEqual(python_result["seed"], seed)
        self.assertIn(python_result["win_rate"], (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0))
        self.assertGreater(python_result["mean_score"], 0.0)
        self.assertGreaterEqual(python_result["max_tile"], 16)
        _assert_power_of_two(self, int(python_result["max_tile"]))
        self.assertGreater(python_result["mean_moves"], 10.0)
        self.assertGreaterEqual(python_result["std_score"], 0.0)
        self.assertGreaterEqual(python_result["elapsed_seconds"], 0.0)
        self.assertNotIn("Traceback", completed.stderr)

        # Same checkpoint and seed through the fast Numba backend: both backends
        # must report plausible, consistent metrics (different RNG streams, so
        # the individual games differ, but the scale must agree).
        numba_json = self.tmp / "eval_numba_3.json"
        completed = run_cli(
            EVALUATE_SCRIPT,
            "--checkpoint", self.final_checkpoint,
            "--games", 3,
            "--seed", seed,
            "--json", numba_json,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + completed.stderr)
        numba_result = _read_json(numba_json)["results"][0]
        self.assertEqual(numba_result["seed"], seed)
        self.assertEqual(numba_result["games"], 3)
        self.assertIn(numba_result["win_rate"], (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0))
        for result in (python_result, numba_result):
            self.assertGreater(result["mean_score"], 100.0)
            self.assertLess(result["mean_score"], 200000.0)
            self.assertGreaterEqual(result["max_tile"], 16)
        ratio = python_result["mean_score"] / max(1.0, numba_result["mean_score"])
        self.assertGreater(ratio, 0.05, msg=f"python/numba mean score ratio {ratio}")
        self.assertLess(ratio, 20.0, msg=f"python/numba mean score ratio {ratio}")

    def test_evaluate_all_gracefully(self) -> None:
        output = self.tmp / "eval_all.json"
        completed = run_cli(EVALUATE_SCRIPT, "--all", "--games", 1, "--quiet", "--json", output, timeout=180)
        if completed.returncode == 0:
            payload = _read_json(output)
            self.assertEqual(payload["backend"], "numba")
            results = payload["results"]
            self.assertEqual(len(results), 3)
            self.assertEqual(
                {result["algorithm"] for result in results},
                {"q-learning", "td-state", "td-afterstate"},
            )
            for result in results:
                self.assertEqual(result["games"], 1)
                self.assertIn(result["win_rate"], (0.0, 1.0))
                self.assertGreater(result["mean_score"], 0.0)
        elif completed.returncode == 1 and "checkpoint not found" in completed.stderr:
            self.skipTest("promoted checkpoints are not available in outputs/checkpoints yet")
        else:
            self.fail(f"--all failed unexpectedly: rc={completed.returncode} stderr={completed.stderr!r}")


# ===========================================================================
# 3. Tiny reproduce campaign: aggregation, promotion, resume, curves
# ===========================================================================
@unittest.skipIf(QUICK, QUICK_REASON)
class TinyCampaignTests(unittest.TestCase):
    """Smoke-tests main/reproduce.py with 2 runs x 3 algorithms x 300 games."""

    RUNS = 2
    GAMES = 300
    EVAL_INTERVAL = 150
    CURVE_EVAL_GAMES = 5
    FINAL_EVAL_GAMES = 10

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rl2048_cli_campaign_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.checkpoint_dir = cls.tmp / "checkpoints"
        cls.log_dir = cls.tmp / "logs"
        cls.arguments = [
            "--runs", cls.RUNS,
            "--games", cls.GAMES,
            "--eval-interval", cls.EVAL_INTERVAL,
            "--curve-eval-games", cls.CURVE_EVAL_GAMES,
            "--final-eval-games", cls.FINAL_EVAL_GAMES,
            "--workers", 2,
            "--poll-seconds", 0.2,
            "--checkpoint-dir", cls.checkpoint_dir,
            "--log-dir", cls.log_dir,
        ]
        cls.campaign = run_cli(REPRODUCE_SCRIPT, *cls.arguments, timeout=300)
        cls.summary_path = cls.log_dir / "summary.json"
        cls.curves_path = cls.log_dir / "learning_curves.csv"
        cls.summary = _read_json(cls.summary_path) if cls.summary_path.exists() else {}

    def test_reproduce_exits_zero_and_creates_artifacts(self) -> None:
        self.assertEqual(self.campaign.returncode, 0, msg=self.campaign.stdout + "\n" + self.campaign.stderr)
        self.assertIn("campaign training phase finished", self.campaign.stdout)
        self.assertIn("2048 n-tuple TD experiment", self.campaign.stdout)
        self.assertIn("summary json", self.campaign.stdout)
        self.assertIn("learning curves", self.campaign.stdout)
        self.assertTrue(self.summary_path.exists())
        self.assertTrue(self.curves_path.exists())
        for algorithm in config.ALGORITHMS:
            for run in range(self.RUNS):
                run_json = self.log_dir / f"{algorithm}_run{run:02d}.json"
                run_csv = self.log_dir / f"{algorithm}_run{run:02d}.csv"
                console = self.log_dir / f"{algorithm}_run{run:02d}.console.log"
                self.assertTrue(run_json.exists(), msg=str(run_json))
                self.assertTrue(run_csv.exists(), msg=str(run_csv))
                self.assertTrue(console.exists(), msg=str(console))
                self.assertTrue((self.checkpoint_dir / "cache" / f"{algorithm}_run{run:02d}_final.npz").exists())

    def test_summary_schema_and_protocol(self) -> None:
        data = self.summary
        self.assertEqual(data["completed_runs"], {algorithm: self.RUNS for algorithm in config.ALGORITHMS})
        # aggregate_campaign records the project (paper) protocol constants in
        # summary.json["protocol"]; the actual tiny run sizes live in the
        # per-run configs.  For the full campaign both are identical.
        protocol = data["protocol"]
        self.assertAlmostEqual(protocol["alpha"], config.ALPHA, places=12)
        self.assertAlmostEqual(protocol["epsilon"], config.EPSILON, places=12)
        self.assertEqual(protocol["games"], config.TRAIN_GAMES)
        self.assertEqual(protocol["runs"], config.NUM_RUNS)
        self.assertEqual(protocol["eval_games"], config.EVAL_GAMES)
        self.assertEqual(protocol["curve_eval_interval"], config.CURVE_EVAL_INTERVAL)
        self.assertEqual(protocol["curve_eval_games"], config.CURVE_EVAL_GAMES)
        self.assertEqual(protocol["total_weights"], config.TOTAL_WEIGHTS)
        self.assertEqual(protocol["num_tuples"], config.NUM_TUPLES)
        self.assertEqual(protocol["network"], config.NETWORK)

        # Paper-style table: 4 columns, 3 rows, no "Best" column.
        table = data["table"]
        self.assertEqual(table["header"], ["Algorithm", "Winning rate", "Total score", "CPU time [s]"])
        self.assertEqual(len(table["rows"]), 3)
        for row, algorithm in zip(table["rows"], config.ALGORITHMS):
            self.assertEqual(len(row), 4)
            self.assertEqual(row[0], config.ALGORITHM_LABELS[algorithm])
            stats = data["algorithms"][algorithm]
            self.assertEqual(row[1], campaign.format_pm(stats["win_rate"], 4))
            self.assertEqual(row[2], campaign.format_pm(stats["total_score"], 1))
            self.assertEqual(row[3], campaign.format_pm(stats["cpu_time_seconds"], 1))

        for algorithm in config.ALGORITHMS:
            stats = data["algorithms"][algorithm]
            self.assertEqual(stats["algorithm"], algorithm)
            self.assertEqual(stats["label"], config.ALGORITHM_LABELS[algorithm])
            self.assertEqual(stats["n_runs"], self.RUNS)
            self.assertEqual(stats["runs_requested"], self.RUNS)
            self.assertEqual(stats["incomplete_runs"], [])
            self.assertEqual([row["run"] for row in stats["runs"]], list(range(self.RUNS)))
            for metric in ("win_rate", "total_score", "cpu_time_seconds"):
                entry = stats[metric]
                self.assertEqual(entry["n"], self.RUNS)
                self.assertGreaterEqual(entry["ci_half"], 0.0, msg=f"{algorithm} {metric}: {entry}")
                self.assertLess(entry["ci_half"], 1e9, msg=f"{algorithm} {metric}: {entry}")
                self.assertGreaterEqual(entry["std"], 0.0)
            self.assertGreaterEqual(stats["win_rate"]["mean"], 0.0)
            self.assertLessEqual(stats["win_rate"]["mean"], 1.0)
            self.assertGreater(stats["total_score"]["mean"], 0.0)
            self.assertGreater(stats["cpu_time_seconds"]["mean"], 0.0)

        # Promotions: 3 entries, each pointing at an existing promoted checkpoint.
        self.assertEqual(len(data["promotions"]), 3)
        for promotion, algorithm in zip(data["promotions"], config.ALGORITHMS):
            self.assertEqual(promotion["algorithm"], algorithm)
            promoted = Path(promotion["promoted"])
            self.assertEqual(promoted, self.checkpoint_dir / f"{algorithm}.npz")
            self.assertTrue(promoted.exists(), msg=str(promoted))
            self.assertIn(promotion["selected_run"], range(self.RUNS))

        # Learning curves: 3 algorithms x 2 evaluation points.
        curves = data["learning_curves"]
        self.assertEqual(len(curves), 3 * 2)
        self.assertEqual(
            [row["algorithm"] for row in curves],
            [algorithm for algorithm in config.ALGORITHMS for _ in range(2)],
        )
        for row in curves:
            self.assertEqual(set(row), set(CURVE_CSV_HEADER))
            self.assertEqual(row["trained_games"], self.EVAL_INTERVAL if row["eval_games"] == self.CURVE_EVAL_GAMES else self.GAMES)
            self.assertEqual(row["n_runs"], self.RUNS)
            self.assertIn(row["trained_games"], (self.EVAL_INTERVAL, self.GAMES))
            self.assertIn(row["eval_games"], (self.CURVE_EVAL_GAMES, self.FINAL_EVAL_GAMES))
            self.assertTrue(0.0 <= row["win_rate_mean"] <= 1.0)
            self.assertGreaterEqual(row["score_mean"], 0.0)
            self.assertGreaterEqual(row["win_rate_ci_half"], 0.0)
            self.assertGreaterEqual(row["score_ci_half"], 0.0)
        self.assertEqual(Path(data["learning_curves_csv"]), self.curves_path)

        # The report tooling accepts the generated summary and curves.
        from tests.report import common, table_results

        loaded = table_results.load_summary(self.summary_path)
        self.assertEqual(loaded.completed_runs, {algorithm: self.RUNS for algorithm in config.ALGORITHMS})
        self.assertEqual(loaded.table_rows, table["rows"])
        curves_data = common.load_curves(
            summary_path=self.summary_path,
            curves_path=self.curves_path,
            source="summary",
            expect_runs=self.RUNS,
            expect_games=self.GAMES,
        )
        self.assertEqual(curves_data.n_runs_values(), [self.RUNS])
        self.assertEqual(curves_data.grid(), [self.EVAL_INTERVAL, self.GAMES])

    def test_run_logs_and_checkpoints_are_completed(self) -> None:
        from src.reproduce.models.serialization import load_checkpoint, read_checkpoint_metadata

        for algorithm in config.ALGORITHMS:
            for run in range(self.RUNS):
                data = _read_json(self.log_dir / f"{algorithm}_run{run:02d}.json")
                self.assertEqual(data["status"], "completed")
                self.assertEqual(data["algorithm"], algorithm)
                self.assertEqual(data["run"], run)
                self.assertEqual(data["trained_games"], self.GAMES)
                self.assertEqual(data["config"]["games"], self.GAMES)
                self.assertEqual(data["config"]["curve_eval_games"], self.CURVE_EVAL_GAMES)
                self.assertEqual(data["config"]["final_eval_games"], self.FINAL_EVAL_GAMES)
                self.assertEqual(len(data["evaluations"]), 2)
                self.assertEqual([row["trained_games"] for row in data["evaluations"]], [self.EVAL_INTERVAL, self.GAMES])
                self.assertEqual(data["final"]["trained_games"], self.GAMES)
                self.assertEqual(data["final"]["eval_games"], self.FINAL_EVAL_GAMES)
                final_path = Path(data["extra"]["checkpoint_final"])
                self.assertTrue(final_path.exists(), msg=str(final_path))
                value_fn, metadata = load_checkpoint(final_path)
                self.assertEqual(metadata["algorithm"], algorithm)
                self.assertEqual(metadata["run"], run)
                self.assertEqual(metadata["trained_games"], self.GAMES)
                self.assertEqual(metadata["eval_games"], self.FINAL_EVAL_GAMES)
                expected_shape = (
                    (4, config.NUM_TUPLES, config.TUPLE_WEIGHTS)
                    if algorithm == "q-learning"
                    else (config.NUM_TUPLES, config.TUPLE_WEIGHTS)
                )
                self.assertEqual(value_fn.weights.shape, expected_shape)
                # CSV log: exact header, 2 rows.
                header, rows = _read_csv(self.log_dir / f"{algorithm}_run{run:02d}.csv")
                self.assertEqual(header, TRAIN_CSV_HEADER)
                self.assertEqual(len(rows), 2)
                self.assertEqual([int(row[0]) for row in rows], [self.EVAL_INTERVAL, self.GAMES])
                self.assertEqual(int(rows[-1][5]), self.FINAL_EVAL_GAMES)
                # Console log captured the training output.
                console = (self.log_dir / f"{algorithm}_run{run:02d}.console.log").read_text(encoding="utf-8", errors="replace")
                self.assertIn(f"[{algorithm} run{run:02d}]", console)
                self.assertIn("done:", console)

    def test_promoted_checkpoints_metadata_and_usage(self) -> None:
        from src.reproduce.models.serialization import load_checkpoint, read_checkpoint_metadata

        for algorithm in config.ALGORITHMS:
            promoted = self.checkpoint_dir / f"{algorithm}.npz"
            self.assertTrue(promoted.exists(), msg=str(promoted))
            metadata = read_checkpoint_metadata(promoted)
            self.assertEqual(metadata["algorithm"], algorithm)
            self.assertEqual(metadata["selection"], "best-final-winning-rate")
            runs = self.summary["algorithms"][algorithm]["runs"]
            best = max(runs, key=lambda row: (row["win_rate"], row["mean_score"], -row["run"]))
            self.assertEqual(metadata["selected_run"], best["run"])
            self.assertAlmostEqual(metadata["selected_win_rate"], best["win_rate"], places=12)
            self.assertAlmostEqual(metadata["selected_mean_score"], best["mean_score"], places=6)
            self.assertEqual(Path(metadata["source_checkpoint"]), self.checkpoint_dir / "cache" / f"{algorithm}_run{best['run']:02d}_final.npz")
            self.assertIn("promoted_at", metadata)
            value_fn, _ = load_checkpoint(promoted)
            expected_shape = (
                (4, config.NUM_TUPLES, config.TUPLE_WEIGHTS)
                if algorithm == "q-learning"
                else (config.NUM_TUPLES, config.TUPLE_WEIGHTS)
            )
            self.assertEqual(value_fn.weights.shape, expected_shape)

        # A promoted checkpoint is directly usable by main/evaluate.py.
        output = self.tmp / "eval_promoted.json"
        completed = run_cli(
            EVALUATE_SCRIPT,
            "--checkpoint", self.checkpoint_dir / "td-afterstate.npz",
            "--games", 5,
            "--json", output,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + completed.stderr)
        payload = _read_json(output)
        self.assertEqual(len(payload["results"]), 1)
        result = payload["results"][0]
        self.assertEqual(result["algorithm"], "td-afterstate")
        self.assertEqual(result["games"], 5)
        self.assertIn(result["win_rate"], [index / 5.0 for index in range(6)])
        self.assertGreater(result["mean_score"], 0.0)

    def test_learning_curves_csv_matches_run_logs(self) -> None:
        header, raw_rows = _read_csv(self.curves_path)
        self.assertEqual(header, CURVE_CSV_HEADER)
        self.assertEqual(len(raw_rows), 6)
        rows = [dict(zip(header, raw_row)) for raw_row in raw_rows]
        self.assertEqual(
            [row["algorithm"] for row in rows],
            [algorithm for algorithm in config.ALGORITHMS for _ in range(2)],
        )
        # Recompute every aggregate independently from the run JSON logs.
        for algorithm in config.ALGORITHMS:
            algorithm_rows = [row for row in rows if row["algorithm"] == algorithm]
            self.assertEqual([int(row["trained_games"]) for row in algorithm_rows], [self.EVAL_INTERVAL, self.GAMES])
            self.assertEqual([int(row["eval_games"]) for row in algorithm_rows], [self.CURVE_EVAL_GAMES, self.FINAL_EVAL_GAMES])
            self.assertEqual([int(row["n_runs"]) for row in algorithm_rows], [self.RUNS, self.RUNS])
            run_logs = [_read_json(self.log_dir / f"{algorithm}_run{run:02d}.json") for run in range(self.RUNS)]
            for point_index, point in enumerate((self.EVAL_INTERVAL, self.GAMES)):
                row = algorithm_rows[point_index]
                wins: list[float] = []
                scores: list[float] = []
                for log in run_logs:
                    evaluation = next(item for item in log["evaluations"] if item["trained_games"] == point)
                    wins.append(float(evaluation["win_rate"]))
                    scores.append(float(evaluation["mean_score"]))
                mean_win = sum(wins) / len(wins)
                mean_score = sum(scores) / len(scores)
                # For two runs: CI = t_{0.975,1} * |a - b| / 2.
                win_ci = 12.7062 * abs(wins[0] - wins[1]) / 2.0
                score_ci = 12.7062 * abs(scores[0] - scores[1]) / 2.0
                self.assertAlmostEqual(float(row["win_rate_mean"]), mean_win, places=9)
                self.assertAlmostEqual(float(row["win_rate_ci_half"]), win_ci, places=6)
                self.assertAlmostEqual(float(row["score_mean"]), mean_score, places=6)
                self.assertAlmostEqual(float(row["score_ci_half"]), score_ci, places=6)
                self.assertTrue(0.0 <= float(row["win_rate_mean"]) <= 1.0)
                self.assertGreaterEqual(float(row["score_mean"]), 0.0)
        # CSV and summary.json carry identical numbers.
        summary_curves = self.summary["learning_curves"]
        self.assertEqual(len(summary_curves), len(rows))
        for csv_row, summary_row in zip(rows, summary_curves):
            self.assertEqual(csv_row["algorithm"], summary_row["algorithm"])
            self.assertEqual(int(csv_row["trained_games"]), int(summary_row["trained_games"]))
            for key in ("win_rate_mean", "win_rate_ci_half", "score_mean", "score_ci_half"):
                self.assertAlmostEqual(float(csv_row[key]), float(summary_row[key]), places=9)

    def test_reproduce_resume_is_idempotent(self) -> None:
        # Running the same command again must skip every completed run and
        # re-aggregate without duplicating rows or changing the results.
        completed = run_cli(REPRODUCE_SCRIPT, *self.arguments, timeout=180)
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + "\n" + completed.stderr)
        self.assertIn("0 to run", completed.stdout)
        self.assertIn("already complete", completed.stdout)
        self.assertNotIn("start td-afterstate", completed.stdout)
        self.assertNotIn("start q-learning", completed.stdout)
        summary = _read_json(self.summary_path)
        self.assertEqual(summary["completed_runs"], {algorithm: self.RUNS for algorithm in config.ALGORITHMS})
        header, rows = _read_csv(self.curves_path)
        self.assertEqual(header, CURVE_CSV_HEADER)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(summary["learning_curves"]), 6)
        for algorithm in config.ALGORITHMS:
            self.assertEqual(summary["algorithms"][algorithm]["n_runs"], self.RUNS)
            self.assertEqual(len(summary["algorithms"][algorithm]["runs"]), self.RUNS)
            self.assertAlmostEqual(summary["algorithms"][algorithm]["win_rate"]["mean"], self.summary["algorithms"][algorithm]["win_rate"]["mean"], places=12)
            self.assertAlmostEqual(summary["algorithms"][algorithm]["total_score"]["mean"], self.summary["algorithms"][algorithm]["total_score"]["mean"], places=9)
        for promotion, algorithm in zip(summary["promotions"], config.ALGORITHMS):
            self.assertEqual(promotion["selected_run"], self.summary["promotions"][config.ALGORITHMS.index(algorithm)]["selected_run"])
            self.assertTrue(Path(promotion["promoted"]).exists())


if __name__ == "__main__":
    unittest.main()
