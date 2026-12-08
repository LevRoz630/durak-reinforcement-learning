"""Collect and analyse the learner-comparison runs (docs/research/learners/preregistration.md).

Usage (repo root): .venv/bin/python scripts/analyze_learners.py [--collect]
  --collect  first copy train_log.csv, config.json and final_eval.json (if present) of
             every runs/main_<learner>_s<seed>/ to results/learners/<learner>_s<seed>/
Writes results/learners/summary.json, results/learners/summary.md and the figures in
results/learners/figures/. Uses only files under results/learners/.
"""

import csv
import glob
import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LEARNERS = ["dqn", "nfsp", "ppo", "dmc", "bcppo"]
LABEL = {"dqn": "DQN control (vs SimpleAgent)", "nfsp": "NFSP (average policy)", "ppo": "PPO",
         "dmc": "DMC", "bcppo": "Clone SimpleAgent, then PPO"}
SHORT = {"dqn": "DQN", "nfsp": "NFSP", "ppo": "PPO", "dmc": "DMC", "bcppo": "Clone+PPO"}
# Validated categorical palette (fixed order, one hue per learner).
COLOR = {"dqn": "#2a78d6", "nfsp": "#eb6834", "ppo": "#1baf7a", "dmc": "#eda100", "bcppo": "#e87ba4"}
BUDGET = 400_000
THRESHOLDS = [0.3, 0.4, 0.5]
RES = "results/learners"


def collect() -> None:
    for d in sorted(glob.glob("runs/main_*_s*")):
        name = os.path.basename(d)[len("main_"):]
        dst = os.path.join(RES, name)
        os.makedirs(dst, exist_ok=True)
        for f in ("train_log.csv", "config.json", "final_eval.json", "summary.json"):
            if os.path.exists(os.path.join(d, f)):
                shutil.copy(os.path.join(d, f), os.path.join(dst, f))
        if os.path.exists(os.path.join(d, "clone.json")):
            shutil.copy(os.path.join(d, "clone.json"), os.path.join(dst, "clone.json"))


def load():
    runs = {}
    for d in sorted(glob.glob(os.path.join(RES, "*_s*"))):
        name = os.path.basename(d)
        learner, seed = name.rsplit("_s", 1)
        log = os.path.join(d, "train_log.csv")
        rows = list(csv.DictReader(open(log))) if os.path.exists(log) else []
        if not rows:  # run just started, no checkpoint yet
            continue
        games = np.array([int(r["games"]) for r in rows])
        score = np.array([float(r["score_vs_simple"]) for r in rows])
        tsec = np.array([float(r["train_seconds"]) for r in rows])
        fe = os.path.join(d, "final_eval.json")
        runs[(learner, int(seed))] = {
            "games": games, "score": score, "train_seconds": tsec,
            "final": json.load(open(fe)) if os.path.exists(fe) else None}
    return runs


def run_stats(r: dict) -> dict:
    g, s = r["games"], r["score"]
    out = {"last_checkpoint_games": int(g[-1]), "finished": r["final"] is not None}
    for th in THRESHOLDS:
        hit = np.flatnonzero(s >= th)
        out[f"games_to_{th}"] = int(g[hit[0]]) if len(hit) else None
    # Area under the curve over 0..budget, curve taken as 0 before its first point
    # only if it starts at 0 games; for bcppo it starts at the clone (5,000 games), and
    # the 0..5,000 stretch is counted at the clone's score (preregistered as "reported as such").
    if g[-1] >= BUDGET:
        gg = np.concatenate([[0], g]) if g[0] > 0 else g
        ss = np.concatenate([[s[0]], s]) if g[0] > 0 else s
        out["auc"] = float(np.trapezoid(ss, gg) / gg[-1])
    else:
        out["auc"] = None
    span = r["train_seconds"][-1]
    out["games_per_second"] = float((g[-1] - g[0]) / span) if span > 0 else None
    if r["final"]:
        f = r["final"]
        out |= {"final_score": f["score"], "final_ci95": f["score_ci95"], "final_win_rate": f["win_rate"],
                "final_draw_rate": f["draw_rate"], "final_loss_rate": f["loss_rate"]}
    return out


def verdict(stats: list[dict]) -> str:
    fin = [s for s in stats if s["finished"]]
    if not fin:
        return "no finished seed"
    if all(s["final_ci95"][0] > 0.5 for s in fin):
        return "beats SimpleAgent"
    if all(s["final_ci95"][1] < 0.5 for s in fin):
        return "loses to SimpleAgent"
    return "not decided"


def figures(runs) -> None:
    os.makedirs(os.path.join(RES, "figures"), exist_ok=True)
    for xscale in ("log", "linear"):
        fig, ax = plt.subplots(figsize=(8, 5))
        ends = []  # (x, y, label) of each curve's end, labelled after all curves are drawn
        for lr in LEARNERS:
            seeds = sorted(s for (l2, s) in runs if l2 == lr)
            if not seeds:
                continue
            # Common grid: checkpoints of the run with the fewest points (rounds to the
            # same preregistered schedule), values interpolated per seed.
            grid = min((runs[(lr, s)]["games"] for s in seeds), key=len)
            ys = np.array([np.interp(grid, runs[(lr, s)]["games"], runs[(lr, s)]["score"]) for s in seeds])
            x = np.maximum(grid, 100) if xscale == "log" else grid
            ax.plot(x, ys.mean(0), color=COLOR[lr], lw=2, label=f"{LABEL[lr]} ({len(seeds)} seed{'s' * (len(seeds) > 1)})")
            if len(seeds) > 1:
                ax.fill_between(x, ys.min(0), ys.max(0), color=COLOR[lr], alpha=0.18, lw=0)
            ends.append([x[-1], ys.mean(0)[-1], SHORT[lr]])
        # Spread end labels apart vertically so curves ending close together stay readable.
        ends.sort(key=lambda e: e[1])
        label_y = [e[1] for e in ends]
        for i in range(1, len(label_y)):
            label_y[i] = max(label_y[i], label_y[i - 1] + 0.035)
        for (ex, ey, name), ly in zip(ends, label_y):
            ax.annotate(name, (ex, ey), xytext=(ex * 1.015, ly), textcoords="data", xycoords="data",
                        ha="left", va="center", fontsize=9, color="#333333")
        ax.axhline(0.5, color="#888888", lw=1, ls="--")
        ax.text(ax.get_xlim()[0], 0.505, " level with SimpleAgent", fontsize=8, color="#555555", va="bottom")
        ax.set_xscale(xscale)
        ax.set_xlabel("games played (log scale; the starting point at 0 games is drawn at 100)" if xscale == "log" else "games played")
        ax.set_ylabel("score against SimpleAgent (500 deals, seats swapped)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title("Learning curves: mean over seeds, band = lowest to highest seed", fontsize=11)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "figures", f"curves_{xscale}.png"), dpi=140)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ypos = 0
    ticks, labels = [], []
    for lr in LEARNERS:
        for s in sorted(s for (l2, s) in runs if l2 == lr):
            f = runs[(lr, s)]["final"]
            if not f:
                continue
            lo, hi = f["score_ci95"]
            ax.plot([lo, hi], [ypos, ypos], color=COLOR[lr], lw=2)
            ax.plot(f["score"], ypos, "o", color=COLOR[lr], ms=8, mec="white", mew=2)
            ticks.append(ypos)
            labels.append(f"{SHORT[lr]} seed {s}")
            ypos += 1
        ypos += 0.5
    ax.axvline(0.5, color="#888888", lw=1, ls="--")
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("final score against SimpleAgent, 2,000 deals, 95% CI")
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "figures", "final_scores.png"), dpi=140)
    plt.close(fig)


def main() -> None:
    if "--collect" in sys.argv:
        collect()
    runs = load()
    summary = {}
    lines = ["| Learner | Seed | Final score [95% CI] | Win / draw / loss | Games to 0.3 / 0.4 / 0.5 | AUC | Games/s |",
             "|---|---|---|---|---|---|---|"]
    fmt = lambda v: "-" if v is None else f"{v:,}"  # noqa: E731
    for lr in LEARNERS:
        seeds = sorted(s for (l2, s) in runs if l2 == lr)
        stats = {s: run_stats(runs[(lr, s)]) for s in seeds}
        fin = [st for st in stats.values() if st["finished"]]
        summary[lr] = {"seeds": stats, "verdict": verdict(list(stats.values())),
                       "mean_final_score": float(np.mean([st["final_score"] for st in fin])) if fin else None}
        for s, st in stats.items():
            fs = (f"{st['final_score']:.3f} [{st['final_ci95'][0]:.3f}, {st['final_ci95'][1]:.3f}]"
                  if st["finished"] else f"running (last checkpoint {st['last_checkpoint_games']:,})")
            wdl = (f"{st['final_win_rate']:.3f} / {st['final_draw_rate']:.3f} / {st['final_loss_rate']:.3f}"
                   if st["finished"] else "-")
            gt = " / ".join(fmt(st[f"games_to_{t}"]) for t in THRESHOLDS)
            auc = "-" if st["auc"] is None else f"{st['auc']:.3f}"
            gps = "-" if st["games_per_second"] is None else f"{st['games_per_second']:.0f}"
            lines.append(f"| {LABEL[lr]} | {s} | {fs} | {wdl} | {gt} | {auc} | {gps} |")
    lines.append("")
    for lr in LEARNERS:
        m = summary[lr]["mean_final_score"]
        lines.append(f"- {LABEL[lr]}: {summary[lr]['verdict']}"
                     + (f", mean final score over finished seeds {m:.3f}" if m is not None else ""))
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(lines) + "\n")
    figures(runs)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
