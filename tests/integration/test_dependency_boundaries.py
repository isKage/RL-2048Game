"""Static dependency-boundary checks for the two-branch package layout."""
from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

#: Only these branch modules may be imported by the thin integration layer:
#: the two public read-only PolicyProvider implementations.
INTEGRATION_ALLOWED_BRANCH_IMPORTS = {
    "src.reproduce.serving.policy_provider",
    "src.deep_rl.ui_adapter",
    "src.post_decision.serving",
}


def _python_files(package: str) -> list[Path]:
    root = SRC / package
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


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


def _imports_from(modules: set[str], prefix: str) -> set[str]:
    return {m for m in modules if m == prefix or m.startswith(prefix + ".")}


class DependencyBoundaryTests(unittest.TestCase):
    def test_branch_packages_are_physically_separate_flat_free(self):
        for old in ("agents", "models", "envs", "training", "serving", "utils", "buffers"):
            self.assertFalse((SRC / old).exists(), f"old root-level src/{old} must not remain")
        for package in ("reproduce", "deep_rl", "common", "integration"):
            self.assertTrue((SRC / package / "__init__.py").is_file(), package)

    def test_reproduce_never_imports_deep_rl(self):
        offenders = {
            str(p.relative_to(ROOT)): sorted(_imports_from(_imported_modules(p), "src.deep_rl"))
            for p in _python_files("reproduce")
            if _imports_from(_imported_modules(p), "src.deep_rl")
        }
        self.assertEqual(offenders, {})

    def test_deep_rl_never_imports_reproduce(self):
        offenders = {
            str(p.relative_to(ROOT)): sorted(_imports_from(_imported_modules(p), "src.reproduce"))
            for p in _python_files("deep_rl")
            if _imports_from(_imported_modules(p), "src.reproduce")
        }
        self.assertEqual(offenders, {})

    def test_common_does_not_depend_on_an_experiment_branch(self):
        for p in _python_files("common"):
            modules = _imported_modules(p)
            self.assertFalse(_imports_from(modules, "src.reproduce"), p)
            self.assertFalse(_imports_from(modules, "src.deep_rl"), p)
            self.assertFalse(_imports_from(modules, "src.integration"), p)

    def test_branches_do_not_import_the_integration_layer(self):
        for package in ("reproduce", "deep_rl", "common", "post_decision"):
            for p in _python_files(package):
                self.assertFalse(_imports_from(_imported_modules(p), "src.integration"), p)

    def test_integration_only_uses_public_branch_loading_interfaces(self):
        for p in _python_files("integration"):
            modules = _imported_modules(p)
            for module in sorted(
                _imports_from(modules, "src.reproduce")
                | _imports_from(modules, "src.deep_rl")
                | _imports_from(modules, "src.post_decision")
            ):
                allowed = any(
                    module == ok or module.startswith(ok + ".")
                    for ok in INTEGRATION_ALLOWED_BRANCH_IMPORTS
                )
                self.assertTrue(allowed, f"{p}: unexpected branch import {module}")
        # No trainer / model internals may be imported by integration.
        for p in _python_files("integration"):
            for module in sorted(_imported_modules(p)):
                for banned in (
                    "src.reproduce.training",
                    "src.reproduce.models",
                    "src.reproduce.agents",
                    "src.deep_rl.trainers",
                    "src.deep_rl.models",
                    "src.deep_rl.agents",
                    "src.post_decision.trainer",
                    "src.post_decision.kernels",
                ):
                    self.assertFalse(
                        module == banned or module.startswith(banned + "."),
                        f"{p}: unexpected internal import {module}",
                    )

    def test_common_contains_only_algorithm_independent_modules(self):
        names = {p.relative_to(SRC / "common").as_posix() for p in _python_files("common")}
        self.assertEqual(
            names,
            {
                "__init__.py",
                "game_rules.py",
                "envs/__init__.py",
                "envs/base.py",
                "envs/game2048_env.py",
            },
        )
        for p in _python_files("common"):
            modules = _imported_modules(p)
            for banned in ("torch", "src.integration"):
                self.assertFalse(_imports_from(modules, banned), f"{p}: {banned}")

    def test_post_decision_branch_does_not_import_the_other_branches(self):
        for p in _python_files("post_decision"):
            modules = _imported_modules(p)
            for prefix in ("src.reproduce", "src.deep_rl", "src.integration"):
                self.assertFalse(_imports_from(modules, prefix), f"{p}: unexpected import {prefix}")

    def test_no_old_flat_src_import_paths_remain_in_python_sources(self):
        pattern = re.compile(r"\bsrc\.(?:agents|models|envs|training|utils|serving)\b")
        offenders = []
        for base in ("src", "main", "tests"):
            for p in (ROOT / base).rglob("*.py"):
                if "__pycache__" in p.parts:
                    continue
                for number, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if pattern.search(line):
                        offenders.append(f"{p.relative_to(ROOT)}:{number}: {line.strip()}")
        self.assertEqual(offenders, [])

    def test_no_old_reproduce_output_paths_remain_in_active_python_sources(self):
        pattern = re.compile(r"outputs[/\\](?:checkpoints|logs|figures)[/\\](?!reproduce\b|deep-rl\b|ui\b|post_decision)")
        offenders = []
        for base in ("src", "main"):
            for p in (ROOT / base).rglob("*.py"):
                if "__pycache__" in p.parts:
                    continue
                for number, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if pattern.search(line):
                        offenders.append(f"{p.relative_to(ROOT)}:{number}: {line.strip()}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
