#!/usr/bin/env python3
"""Export the trained TD-Afterstate checkpoint for the static GitHub Pages site.

The browser cannot read the ``.npz`` file directly (it is a zip archive with
numpy headers), so this script converts it once, at development time, into:

  online/data/weights.bin   float32 little-endian, shape (17, 50625), row-major
  online/data/model.json    manifest: network layout, model card metadata,
                             final evaluation and the learning curve

Run it from anywhere (numpy is the only requirement)::

    python3 online/tools/export_weights.py

The exported weights keep the exact checkpoint layout: tuple t occupies
``weights[t * 50625 : (t + 1) * 50625]`` and the address of a 4-tuple is
``e0 * 3375 + e1 * 225 + e2 * 15 + e3`` (exponents clamped to ``maxExponent``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ONLINE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ONLINE_DIR / "checkpoints" / "post_decision_td_afterstate.npz"
DEFAULT_OUT_DIR = ONLINE_DIR / "data"

MODEL_ID = "post_decision_td_afterstate"
MODEL_NAME = "Post-Decision TD-Afterstate"
ALGORITHM_LABEL = "TD-Afterstate (500k)"
GROUP = "Post-Decision TD (500k)"
DESCRIPTION = (
    "Post-decision TD-Afterstate：17 × 4-tuple n-tuple 网络，500,000 局训练"
    "（α = 0.0025），权重在浏览器本地推理。"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(checkpoint_path: Path, weights32: np.ndarray) -> dict:
    with np.load(checkpoint_path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        tuple_cells = archive["tuple_cells"].astype(int).tolist()
        num_tuples = int(archive["num_tuples"])
        tuple_length = int(archive["tuple_length"])
        num_values = int(archive["num_values"])

    config = metadata.get("config", {})
    final_eval = metadata.get("final_eval") or {}
    history = [
        [
            int(row.get("trained_games", 0)),
            float(row.get("win_rate", 0.0)),
            float(row.get("mean_score", 0.0)),
            int(row.get("max_tile", 0)),
        ]
        for row in metadata.get("history", [])
    ]

    checkpoint_bytes = checkpoint_path.stat().st_size
    return {
        "schema": "rl2048-ntuple-browser-v1",
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "checkpoint": "checkpoints/" + checkpoint_path.name,
            "bytes": checkpoint_bytes,
            "sha256": _sha256(checkpoint_path),
        },
        "model": {
            "id": MODEL_ID,
            "name": MODEL_NAME,
            "group": GROUP,
            "group_order": 2,
            "algorithm": str(metadata.get("method", "td_afterstate")),
            "algorithm_label": ALGORITHM_LABEL,
            "method": str(metadata.get("method", "td_afterstate")),
            "description": DESCRIPTION,
            "trained_games": int(metadata.get("trained_games", config.get("games", 0))),
            "eval_games": int(metadata.get("eval_games", final_eval.get("num_games", 0))),
            "win_rate": float(metadata.get("win_rate", final_eval.get("win_rate", 0.0))),
            "mean_score": float(metadata.get("mean_score", final_eval.get("mean_score", 0.0))),
            "std_score": float(metadata.get("std_score", final_eval.get("std_score", 0.0))),
            "median_score": float(final_eval.get("median_score", 0.0)),
            "max_tile": int(metadata.get("max_tile", final_eval.get("max_tile", 0))),
            "mean_moves": float(metadata.get("mean_moves", final_eval.get("mean_moves", 0.0))),
            "cpu_time_seconds": float(metadata.get("cpu_time_seconds", 0.0)),
        },
        "network": {
            "numTuples": num_tuples,
            "tupleLength": tuple_length,
            "numValues": num_values,
            "maxExponent": int(config.get("max_exponent", 14)),
            "winTile": int(config.get("win_tile", 2048)),
            "positionWeights": [3375, 225, 15, 1],
            "tupleCells": tuple_cells,
            "weightsFile": "weights.bin",
            "weightsDtype": "float32",
            "weightsShape": [int(weights32.shape[0]), int(weights32.shape[1])],
            "weightsByteLength": int(weights32.nbytes),
            "weightsSha256": hashlib.sha256(weights32.tobytes()).hexdigest(),
        },
        "training": {
            "algorithm": str(metadata.get("algorithm", "")),
            "games": int(metadata.get("trained_games", config.get("games", 0))),
            "alpha": float(metadata.get("alpha", 0.0)),
            "gamma": float(metadata.get("gamma", 1.0)),
            "epsilon": float(metadata.get("epsilon", 0.0)),
            "r_sto": float(metadata.get("r_sto", 0.0)),
            "train_seed": int(metadata.get("train_seed", 0)),
            "eval_seed": int(metadata.get("eval_seed", 0)),
            "curve_eval_seed": int(metadata.get("curve_eval_seed", 0)),
            "curve_eval_games": int(metadata.get("curve_eval_games", 0)),
            "curve_eval_interval": int(metadata.get("curve_eval_interval", 0)),
            "cpu_time_seconds": float(metadata.get("cpu_time_seconds", 0.0)),
            "wall_time_seconds": float(metadata.get("wall_time_seconds", 0.0)),
            "saved_at": str(metadata.get("saved_at", "")),
        },
        "evaluation": final_eval,
        "history": history,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint_path}")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(checkpoint_path, allow_pickle=False) as archive:
        weights = np.asarray(archive["weights"], dtype=np.float64)
        metadata = json.loads(str(archive["metadata"]))
    config = metadata.get("config", {})
    num_tuples = int(config.get("num_tuples", 17))
    tuple_weights = int(config.get("num_values", 15)) ** int(config.get("tuple_length", 4))
    if weights.shape != (num_tuples, tuple_weights):
        raise SystemExit(f"unexpected weights shape: {weights.shape}")
    if not np.isfinite(weights).all():
        raise SystemExit("checkpoint contains non-finite weights")

    weights32 = np.ascontiguousarray(weights, dtype="<f4")
    manifest = build_manifest(checkpoint_path, weights32)

    bin_path = out_dir / "weights.bin"
    json_path = out_dir / "model.json"
    weights32.tofile(bin_path)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)
        handle.write("\n")

    print(f"[export] {bin_path}  ({weights32.nbytes:,} bytes, float32 {weights32.shape})")
    print(f"[export] {json_path}  ({json_path.stat().st_size:,} bytes)")
    print(
        f"[export] model={manifest['model']['name']}  "
        f"trained={manifest['model']['trained_games']:,}  "
        f"win_rate={manifest['model']['win_rate']:.3f}  "
        f"mean_score={manifest['model']['mean_score']:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
