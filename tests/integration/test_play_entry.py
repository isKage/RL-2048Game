"""Tests for the single unified UI entry point (main.play, ``python -m main.play``)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PlayEntryTests(unittest.TestCase):
    def test_module_entry_help_lists_unified_models(self):
        result = subprocess.run(
            [sys.executable, "-m", "main.play", "--help"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=180,
            encoding="utf-8", errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("seven trained RL models", result.stdout)
        self.assertIn("--checkpoint-dir", result.stdout)
        self.assertIn("--no-models", result.stdout)

    def test_script_entry_help_works_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, str(ROOT / "main" / "play.py"), "--help"],
                cwd=tmp, capture_output=True, text=True, timeout=180,
                encoding="utf-8", errors="replace",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("seven trained RL models", result.stdout)

    def test_resolve_legacy_checkpoint_root_maps_to_reproduce_subdir(self):
        from main.play import _resolve_reproduce_checkpoint_dir

        self.assertEqual(_resolve_reproduce_checkpoint_dir(ROOT / "outputs" / "checkpoints"), ROOT / "outputs" / "checkpoints" / "reproduce")
        self.assertEqual(
            _resolve_reproduce_checkpoint_dir(ROOT / "outputs" / "checkpoints" / "reproduce"),
            ROOT / "outputs" / "checkpoints" / "reproduce",
        )

    def test_unified_entry_starts_from_another_cwd_and_serves_seven_grouped_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "main" / "play.py"), "--port", "0", "--seed", "7", "--quiet"],
                cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace",
            )
            try:
                url = None
                lines = []
                deadline = time.time() + 180
                assert process.stdout is not None
                while time.time() < deadline:
                    line = process.stdout.readline()
                    if not line:
                        if process.poll() is not None:
                            break
                        continue
                    lines.append(line)
                    match = re.search(r"http://127\.0\.0\.1:\d+/", line)
                    if match:
                        url = match.group(0)
                        break
                if url is None:
                    stderr_text = process.stderr.read() if process.stderr else ""
                    self.fail("server did not print its URL: " + "".join(lines) + stderr_text)
                with urllib.request.urlopen(url + "api/models", timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                self.assertTrue(payload["available"])
                self.assertEqual(len(payload["models"]), 7)
                self.assertEqual(
                    [m["group"] for m in payload["models"]],
                    ["Reproduce (2014)"] * 3 + ["Deep RL"] * 2 + ["Post-Decision TD (500k)"] * 2,
                )
                self.assertTrue(all(m["available"] for m in payload["models"]))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    unittest.main()
