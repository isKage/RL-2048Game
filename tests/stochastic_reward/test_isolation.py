"""Static isolation check for the stochastic_reward branch.

The production modules under src/stochastic_reward/ and main/stochastic_reward.py
must never import the other experiment branches or the integration layer; only
the algorithm-independent src.common.game_rules primitives are shared.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "stochastic_reward"
MAIN = ROOT / "main" / "stochastic_reward.py"

FORBIDDEN_PREFIXES = (
    "src.reproduce",
    "src.deep_rl",
    "src.post_decision",
    "src.integration",
)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package_parts = list(path.relative_to(ROOT).with_suffix("").parts[:-1])
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package_parts[: len(package_parts) - (node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            if module:
                found.add(module)
    return found


class IsolationTests(unittest.TestCase):
    def _production_files(self) -> list[Path]:
        files = sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)
        files.append(MAIN)
        return files

    def test_production_code_does_not_import_other_branches(self) -> None:
        offenders: dict[str, list[str]] = {}
        for path in self._production_files():
            modules = _imported_modules(path)
            bad = sorted(
                m for m in modules
                if any(m == prefix or m.startswith(prefix + ".") for prefix in FORBIDDEN_PREFIXES)
            )
            if bad:
                offenders[str(path.relative_to(ROOT))] = bad
        self.assertEqual(offenders, {})

    def test_production_code_only_imports_common_plus_stdlib_and_deps(self) -> None:
        allowed_third_party = {"numpy", "numba", "matplotlib"}
        for path in self._production_files():
            for module in _imported_modules(path):
                top = module.split(".")[0]
                if top in ("src", "main"):
                    self.assertIn(
                        module,
                        {"src.common.game_rules", "src.stochastic_reward"}
                        | {f"src.stochastic_reward.{p.stem}" for p in SRC.glob("*.py") if p.stem != "__init__"}
                        | {"main.stochastic_reward"},
                        msg=f"{path}: unexpected project import {module}",
                    )
                    continue
                if top in allowed_third_party:
                    continue
                # stdlib import: importable without third-party site packages
                try:
                    __import__(top)
                except Exception:  # noqa: BLE001
                    self.fail(f"{path}: unexpected non-stdlib import {module}")

    def test_only_shipped_output_locations_are_referenced(self) -> None:
        # The production source must build stochastic_reward output paths via
        # config constants (no hard-coded branch output paths).
        forbidden = (
            "outputs/checkpoints/stochastic_reward",
            "outputs/logs/stochastic_reward",
            "outputs/figures/stochastic_reward",
            "outputs/reports/stochastic_reward",
        )
        for path in self._production_files():
            text = path.read_text(encoding="utf-8")
            for needle in forbidden:
                self.assertNotIn(needle, text, f"{path}: literal output path {needle!r}")
        # The shared rule module is the only cross-branch dependency.
        imports = set()
        for path in self._production_files():
            imports |= _imported_modules(path)
        self.assertIn("src.common.game_rules", imports)


if __name__ == "__main__":
    unittest.main()
