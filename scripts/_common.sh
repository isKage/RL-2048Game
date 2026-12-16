#!/usr/bin/env bash
# Shared helper for scripts/*.sh (macOS / Linux / Git Bash / WSL).
#
# Usage (from another script in scripts/):
#   source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy numba
#   exec "$PYTHON" main/train.py "$@"
#
# Design:
#   * Activate your environment FIRST, then run a script:
#       conda activate rl
#       bash scripts/play.sh --port 8000
#     This helper never calls conda and never guesses an environment name.
#   * It cd's to the project root, picks the first interpreter in the current
#     PATH that can import the requested modules, and exports $PYTHON.
#   * Override the interpreter with:  PYTHON=/path/to/python bash scripts/...
#   * Under WSL it also considers the Windows `python.exe` / `python3.exe`
#     from the inherited Windows PATH, so after activating a Windows conda
#     environment `bash scripts/play.sh` works from WSL too.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

_missing_modules() {
  local py="$1"
  shift
  "$py" -c 'import importlib, sys
missing = []
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception:
        missing.append(name)
print(" ".join(missing))' "$@" 2>/dev/null || echo "__BROKEN__"
}

_is_wsl() {
  [[ -r /proc/version ]] && grep -qi microsoft /proc/version 2>/dev/null
}

_is_windows_shell() {
  case "${OSTYPE:-}" in
    msys*|cygwin*|win32*) return 0 ;;
  esac
  return 1
}

CANDIDATES=()
if [[ -n "${PYTHON:-}" ]]; then
  CANDIDATES+=("$PYTHON")
else
  for name in python python3; do
    if command -v "$name" >/dev/null 2>&1; then
      CANDIDATES+=("$(command -v "$name")")
    fi
  done
  if _is_wsl || _is_windows_shell; then
    for name in python.exe python3.exe; do
      if command -v "$name" >/dev/null 2>&1; then
        CANDIDATES+=("$(command -v "$name")")
      fi
    done
  fi
fi

SELECTED=""
TRIED=""
for candidate in "${CANDIDATES[@]}"; do
  if [[ ! -x "$candidate" ]] && ! command -v "$candidate" >/dev/null 2>&1; then
    TRIED="${TRIED}  - ${candidate}: not executable"$'\n'
    continue
  fi
  # Strip carriage returns: Windows python.exe launched from WSL/Git Bash
  # prints CRLF line endings, which would otherwise look like a non-empty
  # "missing modules" result.
  missing="$(_missing_modules "$candidate" "$@" | tr -d '\r')"
  if [[ "$missing" == "__BROKEN__" ]]; then
    TRIED="${TRIED}  - ${candidate}: cannot run Python"$'\n'
    continue
  fi
  if [[ -z "$missing" ]]; then
    SELECTED="$candidate"
    break
  fi
  TRIED="${TRIED}  - ${candidate}: missing modules: ${missing}"$'\n'
done

if [[ -z "$SELECTED" ]]; then
  REQ="${*:-none}"
  {
    echo "错误：找不到可用的 Python 解释器（需要模块：${REQ}）。"
    if [[ -n "$TRIED" ]]; then
      echo "已尝试："
      printf "%s" "$TRIED"
    fi
    echo
    echo "请先激活环境，再运行命令，例如："
    echo "    conda activate rl"
    echo "    bash scripts/play.sh --port 8000      # 或直接：python main/play.py --port 8000"
    if _is_wsl; then
      echo
      echo "当前 bash 看起来是 WSL：请先在 Windows PowerShell 中执行 conda activate rl，"
      echo "或改用 PowerShell 直接运行："
      echo "    python main/play.py --port 8000       # 或：.\\scripts\\play.ps1 --port 8000"
    fi
    echo
    echo "也可以用 PYTHON=/path/to/python 指定解释器。"
  } >&2
  exit 127
fi

PYTHON="$SELECTED"
export PYTHON