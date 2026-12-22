"""30 independent runs for TD-Afterstate and Coupled Dual-TD (500,000 games each).

Mirrors the 2014 reproduce report's 30-run learning-curve design:

* 30 independent training seeds:  seed = SEED_BASE + run  (20240614 .. 20240643);
* 500,000 games per run, alpha = 0.0025, epsilon = 0;
* greedy learning-curve evaluation every 25,000 games on 200 games;
  the evaluation seeds are disjoint from the training stream
  (curve point j of run r uses seed = seed + 1_000_004 + j);
* final 1,000-game evaluation after 500,000 games, seed = seed + 1_000_003;
* per-point mean over the 30 runs and 95% CI half-width
  t_{0.975,29} * s / sqrt(30)  with t_{0.975,29} = 2.0452;
* the two reproduce-style figures:
    Winning Rate vs training games (x1000), 30 independent runs
    Total Score  vs training games (x1000), 30 independent runs

Everything lives under outputs/*/post_decision/multirun/ and is isolated from
the main 500,000-game single-run results.
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import config, tables
from .kernels import train_afterstate_batch, train_coupled_dual_batch
from .trainer import evaluate_weights, iso_now, read_json, write_json_atomic

N_RUNS: int = 30
SEED_BASE: int = 20240614
EVAL_SEED_OFFSET: int = 1_000_003
CURVE_SEED_OFFSET: int = 1_000_004
GAMES: int = 500_000
CURVE_INTERVAL: int = 25_000
CURVE_EVAL_GAMES: int = 200
FINAL_EVAL_GAMES: int = 1_000
#: two-sided 95% t quantile at df=29 (same constant as reproduce).
T_CRIT_29: float = 2.045229642132703

MULTIRUN_LOG_DIR: Path = config.LOG_DIR / "multirun"
MULTIRUN_FIG_DIR: Path = config.FIGURE_DIR / "multirun"
REPORT_FIG_DIR: Path = config.PROJECT_ROOT / "outputs" / "reports" / "full" / "figures"


# ---------------------------------------------------------------------------
# One independent run
# ---------------------------------------------------------------------------
def eval_points(games: int = GAMES, interval: int = CURVE_INTERVAL) -> list[int]:
    pts = list(range(interval, games + 1, interval))
    if not pts or pts[-1] != games:
        pts.append(games)
    return pts


def run_one(
    method: str,
    run: int,
    *,
    games: int = GAMES,
    curve_interval: int = CURVE_INTERVAL,
    curve_eval_games: int = CURVE_EVAL_GAMES,
    final_eval_games: int = FINAL_EVAL_GAMES,
    save: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train+evaluate one independent run (no checkpoint writes, curve evals only)."""
    cfg = config.get_config(method)
    seed = SEED_BASE + run
    eval_seed = seed + EVAL_SEED_OFFSET
    curve_seed_base = seed + CURVE_SEED_OFFSET
    points = eval_points(games, curve_interval)
    kw = tables.table_kwargs()

    if method == "td_afterstate":
        u_lut = tables.zero_weights(cfg)
        v_lut = None
    elif method == "td_coupled_dual":
        v_lut, u_lut = tables.zero_dual_weights(cfg)
    else:
        raise ValueError(method)

    rng = np.array([seed], dtype=np.uint64)
    history: list[dict[str, Any]] = []
    cpu_total = 0.0
    wall_total = 0.0
    eval_time_total = 0.0
    trained = 0
    started = time.perf_counter()

    for j, point in enumerate(points):
        n = point - trained
        scores = np.empty(n, dtype=np.int64)
        max_tiles = np.empty(n, dtype=np.int64)
        moves = np.empty(n, dtype=np.int64)
        c0 = time.process_time()
        w0 = time.perf_counter()
        if method == "td_afterstate":
            train_afterstate_batch(
                u_lut, cfg.alpha, rng, n, scores, max_tiles, moves, **kw
            )
        else:
            train_coupled_dual_batch(
                v_lut, u_lut, cfg.effective_alpha_v, cfg.effective_alpha_u,
                rng, n, scores, max_tiles, moves, **kw,
            )
        cpu_total += float(time.process_time() - c0)
        wall_total += float(time.perf_counter() - w0)
        trained = point

        is_final = point >= games
        if is_final:
            m = evaluate_weights(method, u_lut, final_eval_games, eval_seed, cfg)
        else:
            m = evaluate_weights(
                method, u_lut, curve_eval_games, curve_seed_base + j, cfg
            )
        el = float(m.get("elapsed_seconds", 0.0))
        eval_time_total += el
        wall_total += el
        row = {
            "trained_games": int(point),
            "win_rate": float(m["win_rate"]),
            "mean_score": float(m["mean_score"]),
            "std_score": float(m["std_score"]),
            "median_score": float(m["median_score"]),
            "max_tile": int(m["max_tile"]),
            "eval_games": int(m["num_games"]),
            "mean_moves": float(m["mean_moves"]),
            "eval_seed": int(m["eval_seed"]),
            "cpu_time_seconds": float(cpu_total),
        }
        history.append(row)
        if verbose:
            print(
                f"[{method} run{run:02d}] games {point:>6} | win {100 * row['win_rate']:6.2f}% | "
                f"score {row['mean_score']:8.1f} | cpu {cpu_total:7.1f}s",
                flush=True,
            )

    final = dict(m)
    final["eval_kind"] = "final"
    result: dict[str, Any] = {
        "method": method,
        "run": int(run),
        "seed": int(seed),
        "eval_seed": int(eval_seed),
        "curve_seed_base": int(curve_seed_base),
        "games": int(games),
        "curve_interval": int(curve_interval),
        "curve_eval_games": int(curve_eval_games),
        "final_eval_games": int(final_eval_games),
        "history": history,
        "final_eval": final,
        "cpu_time_seconds": float(cpu_total),
        "wall_time_seconds": float(wall_total),
        "eval_time_seconds": float(eval_time_total),
        "completed": True,
        "saved_at": iso_now(),
    }
    if save:
        MULTIRUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        write_json_atomic(MULTIRUN_LOG_DIR / f"{method}_run{run:02d}.json", result)
    if verbose:
        print(
            f"[{method} run{run:02d}] FINAL win {100 * final['win_rate']:.2f}% "
            f"score {final['mean_score']:.1f} cpu {cpu_total:.1f}s "
            f"wall {time.perf_counter() - started:.1f}s",
            flush=True,
        )
    return result


def _run_task(task: tuple[str, int, int]) -> dict[str, Any]:
    """Worker wrapper returning a light summary (module-level for pickling)."""
    method, run, games = task
    path = MULTIRUN_LOG_DIR / f"{method}_run{run:02d}.json"
    if path.exists():
        try:
            old = read_json(path)
            if old.get("completed") and int(old.get("games", -1)) == int(games):
                return {
                    "method": method, "run": run, "skipped": True,
                    "win_rate": old["final_eval"]["win_rate"],
                    "mean_score": old["final_eval"]["mean_score"],
                }
        except Exception:
            pass
    res = run_one(method, run, games=games, verbose=False)
    return {
        "method": method,
        "run": run,
        "skipped": False,
        "win_rate": res["final_eval"]["win_rate"],
        "mean_score": res["final_eval"]["mean_score"],
        "cpu_time_seconds": res["cpu_time_seconds"],
    }


# ---------------------------------------------------------------------------
# Aggregate the 30 runs -> summary + curves + figures
# ---------------------------------------------------------------------------
def _mean_ci(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    mean = float(arr.mean())
    if n < 2:
        return mean, 0.0
    std = float(arr.std(ddof=1))
    return mean, float(T_CRIT_29 * std / math.sqrt(n))


def load_runs(method: str, n_runs: int = N_RUNS) -> list[dict[str, Any]]:
    runs = []
    for r in range(n_runs):
        p = MULTIRUN_LOG_DIR / f"{method}_run{r:02d}.json"
        if not p.exists():
            raise FileNotFoundError(p)
        runs.append(read_json(p))
    return runs


def aggregate(n_runs: int = N_RUNS, *, save: bool = True) -> dict[str, Any]:
    """Compute 30-run mean ± 95% CI half-width per curve point and final metrics."""
    methods = list(config.METHODS)
    all_runs = {m: load_runs(m, n_runs) for m in methods}
    n_points = len(all_runs[methods[0]][0]["history"])
    games_list = [int(r["trained_games"]) for r in all_runs[methods[0]][0]["history"]]

    curves: dict[str, list[dict[str, Any]]] = {}
    for m in methods:
        rows = []
        for j in range(n_points):
            wr = [float(r["history"][j]["win_rate"]) for r in all_runs[m]]
            sc = [float(r["history"][j]["mean_score"]) for r in all_runs[m]]
            wm, wc = _mean_ci(wr)
            sm, sc_h = _mean_ci(sc)
            rows.append(
                {
                    "trained_games": games_list[j],
                    "win_rate_mean": wm,
                    "win_rate_ci_half": wc,
                    "total_score_mean": sm,
                    "total_score_ci_half": sc_h,
                    "n_runs": n_runs,
                }
            )
        curves[m] = rows

    final: dict[str, dict[str, Any]] = {}
    for m in methods:
        wr = [float(r["final_eval"]["win_rate"]) for r in all_runs[m]]
        sc = [float(r["final_eval"]["mean_score"]) for r in all_runs[m]]
        cpu = [float(r["cpu_time_seconds"]) for r in all_runs[m]]
        wm, wc = _mean_ci(wr)
        sm, sc_h = _mean_ci(sc)
        cm, cc = _mean_ci(cpu)
        final[m] = {
            "n_runs": n_runs,
            "win_rate_mean": wm,
            "win_rate_ci_half": wc,
            "total_score_mean": sm,
            "total_score_ci_half": sc_h,
            "cpu_time_seconds_mean": cm,
            "cpu_time_seconds_ci_half": cc,
            "win_rate_min": float(np.min(wr)),
            "win_rate_max": float(np.max(wr)),
            "total_score_min": float(np.min(sc)),
            "total_score_max": float(np.max(sc)),
        }

    summary: dict[str, Any] = {
        "branch": "post_decision",
        "kind": "multirun_30",
        "protocol": {
            "n_runs": n_runs,
            "games": GAMES,
            "curve_interval": CURVE_INTERVAL,
            "curve_eval_games": CURVE_EVAL_GAMES,
            "final_eval_games": FINAL_EVAL_GAMES,
            "seed_base": SEED_BASE,
            "eval_seed_offset": EVAL_SEED_OFFSET,
            "curve_seed_offset": CURVE_SEED_OFFSET,
            "alpha": 0.0025,
            "epsilon": 0.0,
            "t_crit_29": T_CRIT_29,
        },
        "curves": curves,
        "final": final,
        "saved_at": iso_now(),
    }
    if save:
        MULTIRUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        write_json_atomic(MULTIRUN_LOG_DIR / "summary.json", summary)
        _write_curve_csv(summary)
    return summary


def _write_curve_csv(summary: dict[str, Any]) -> Path:
    import csv

    path = MULTIRUN_LOG_DIR / "learning_curves.csv"
    fields = [
        "method", "trained_games", "win_rate_mean", "win_rate_ci_half",
        "total_score_mean", "total_score_ci_half", "n_runs",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for m, rows in summary["curves"].items():
            for row in rows:
                d = dict(row)
                d["method"] = m
                w.writerow(d)
    return path


# ---------------------------------------------------------------------------
# Figures (reproduce-style: mean line + 95% CI band, x in thousands)
# ---------------------------------------------------------------------------
COLORS = {"td_afterstate": "#2563eb", "td_coupled_dual": "#dc2626"}
LABELS = {"td_afterstate": "TD-Afterstate", "td_coupled_dual": "Coupled Dual-TD"}
MARKERS = {"td_afterstate": "o", "td_coupled_dual": "s"}


def plot_curves(summary: dict[str, Any], *, out_dir: Path | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, FormatStrFormatter

    out_dir = Path(out_dir) if out_dir is not None else MULTIRUN_FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    specs = [
        ("win_rate", "win_rate_mean", "win_rate_ci_half", "Winning rate",
         "learning_curves_winning_rate", (0.0, 1.0), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
         FormatStrFormatter("%.1f")),
        ("total_score", "total_score_mean", "total_score_ci_half", "Total score",
         "learning_curves_total_score", None, None, None),
    ]

    for metric, field, cif, ylabel, fname, ylim, yticks, yfmt in specs:
        fig, ax = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
        for m in config.METHODS:
            rows = summary["curves"][m]
            x = [row["trained_games"] / 1000.0 for row in rows]
            y = [row[field] for row in rows]
            h = [row[cif] for row in rows]
            lo = [max((ylim[0] if ylim else 0.0), v - hh) for v, hh in zip(y, h)]
            hi = [v + hh for v, hh in zip(y, h)]
            if ylim is not None:
                hi = [min(ylim[1], v) for v in hi]
            ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.16, linewidth=0.0, zorder=2)
            ax.plot(x, y, color=COLORS[m], marker=MARKERS[m], markersize=3.6,
                    markerfacecolor=COLORS[m], markeredgecolor="white",
                    markeredgewidth=0.5, linewidth=1.8, zorder=3, label=LABELS[m])

        if ylim is None:
            top = max(
                row[field] + row[cif]
                for m in config.METHODS for row in summary["curves"][m]
            )
            top = math.ceil(top / 10000.0) * 10000.0
            ylim = (0.0, top)
            yticks = list(np.arange(0.0, top + 1, 10000.0))
        ax.set_xlim(0.0, 500.0)
        ax.set_xticks(list(range(0, 501, 125)))
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if yfmt is not None:
            ax.yaxis.set_major_formatter(yfmt)
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("Training games (×1000)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", axis="both", color="#dbe2ea", linewidth=0.6, alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            title="α = 0.0025 · 30 independent runs · shaded: 95% CI",
            loc="lower right", frameon=True, framealpha=0.94, facecolor="white",
            edgecolor="#dbe2ea", fontsize=8.5,
        )

        for suffix in (".pdf", ".png"):
            p = out_dir / f"{fname}{suffix}"
            fig.savefig(p, bbox_inches="tight")
            written.append(p)
        plt.close(fig)
    return written


def copy_report_figures(*, src_dir: Path | None = None, dst_dir: Path | None = None) -> list[Path]:
    import shutil

    src = Path(src_dir) if src_dir is not None else MULTIRUN_FIG_DIR
    dst = Path(dst_dir) if dst_dir is not None else REPORT_FIG_DIR
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for name in ("winning_rate", "total_score"):
        s = src / f"learning_curves_{name}.pdf"
        d = dst / f"post_decision_multirun_{name}.pdf"
        if s.exists():
            shutil.copyfile(s, d)
            out.append(d)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_campaign(workers: int = 6, games: int = GAMES, n_runs: int = N_RUNS) -> None:
    tasks = []
    for r in range(n_runs):
        for m in config.METHODS:
            tasks.append((m, r, games))
    MULTIRUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[multirun] {len(tasks)} tasks, {workers} workers, games={games}", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_task, t) for t in tasks]
        for fut in as_completed(futs):
            info = fut.result()
            done += 1
            print(
                f"[{done}/{len(tasks)}] {info['method']} run{info['run']:02d} "
                f"{'skip' if info.get('skipped') else 'done'}: win {100 * info['win_rate']:.2f}% "
                f"score {info['mean_score']:.1f}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
    print(f"[multirun] all tasks done in {time.time() - t0:.0f}s", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="30 independent runs: TD-Afterstate vs Coupled Dual-TD")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--games", type=int, default=GAMES)
    p.add_argument("--n-runs", type=int, default=N_RUNS)
    p = sub.add_parser("aggregate")
    p.add_argument("--n-runs", type=int, default=N_RUNS)
    p = sub.add_parser("plot")
    args = parser.parse_args(argv)

    if args.cmd == "run":
        run_campaign(args.workers, args.games, args.n_runs)
    elif args.cmd == "aggregate":
        s = aggregate(args.n_runs)
        for m in config.METHODS:
            f = s["final"][m]
            print(
                f"{m}: win {100 * f['win_rate_mean']:.2f}% ± {100 * f['win_rate_ci_half']:.2f} "
                f"| score {f['total_score_mean']:.1f} ± {f['total_score_ci_half']:.1f} "
                f"| cpu {f['cpu_time_seconds_mean']:.1f} ± {f['cpu_time_seconds_ci_half']:.1f}"
            )
    elif args.cmd == "plot":
        s = aggregate(save=True)
        figs = plot_curves(s)
        copy_report_figures()
        print("figures:", *[str(p) for p in figs], sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
