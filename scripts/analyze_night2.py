"""Collect and analyse the night-2 runs (docs/research/night2/preregistration.md).

Usage (repo root): .venv/bin/python scripts/analyze_night2.py [--collect]
  --collect  first copy the results of runs/n2_*, runs/br_*, runs/crossplay/*.json and
             runs/nfsp_components/*.json (copied back from the compute machine) into
             results/night2/. Cross-play files keep their per-deal results only for games
             against SimpleAgent (needed for the paired greedy-minus-sampled differences).
Writes results/night2/summary.md, summary.json and results/night2/figures/. Reads only
results/night2/ and results/learners/.
"""

import csv
import glob
import itertools
import json
import math
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = "results/night2"
OLD = "results/learners"
FIG = f"{RES}/figures"
SEEDS = [1, 2, 3]
# entrant prefix -> label
LABEL = {"ppo": "PPO (sampled)", "ppogreedy": "PPO (greedy)", "bcppo": "Clone+PPO (sampled)",
         "bcppogreedy": "Clone+PPO (greedy)", "dmc": "DMC 400k", "dqn": "DQN control",
         "nfsp": "NFSP 400k (avg, sampled)", "dmc4m": "DMC 4M", "nfsp2m": "NFSP 2M (avg, sampled)",
         "ppohist": "PPO + history (sampled)", "ppohistgreedy": "PPO + history (greedy)",
         "dmchist": "DMC + history", "simple": "SimpleAgent"}
ORDER = ["ppo", "ppogreedy", "bcppo", "bcppogreedy", "ppohist", "ppohistgreedy", "dmc", "dmc4m",
         "dmchist", "dqn", "nfsp", "nfsp2m", "simple"]
COLOR = {"dqn": "#2a78d6", "nfsp": "#eb6834", "nfsp2m": "#eb6834", "ppo": "#1baf7a",
         "dmc": "#eda100", "dmc4m": "#eda100", "bcppo": "#e87ba4", "ppohist": "#0b6e4f",
         "dmchist": "#9a6a00"}


# ---------------------------------------------------------------- collect
def collect() -> None:
    for d in sorted(glob.glob("runs/n2_*_s*")) + sorted(glob.glob("runs/br_*")) + sorted(glob.glob("runs/br2m_*")):
        dst = os.path.join(RES, "runs", os.path.basename(d))
        os.makedirs(dst, exist_ok=True)
        for f in ("train_log.csv", "config.json", "final_eval.json", "summary.json"):
            if os.path.exists(os.path.join(d, f)):
                shutil.copy(os.path.join(d, f), os.path.join(dst, f))
    os.makedirs(f"{RES}/crossplay", exist_ok=True)
    for f in sorted(glob.glob("runs/crossplay/*.json")):
        d = json.load(open(f))
        if not f.endswith("__vs__simple.json"):
            d.pop("a_results", None)
        json.dump(d, open(os.path.join(RES, "crossplay", os.path.basename(f)), "w"))
    os.makedirs(f"{RES}/nfsp_components", exist_ok=True)
    for f in sorted(glob.glob("runs/nfsp_components/*.json")):
        shutil.copy(f, os.path.join(RES, "nfsp_components", os.path.basename(f)))


# ---------------------------------------------------------------- helpers
def read_log(path):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None
    key = "score_vs_simple" if "score_vs_simple" in rows[0] else "score_vs_target"
    return {"games": np.array([int(r["games"]) for r in rows]),
            "score": np.array([float(r[key]) for r in rows]),
            "train_seconds": np.array([float(r["train_seconds"]) for r in rows])}


def rows_diag(path):
    """The diag column (JSON text) of the last curve point."""
    return list(csv.DictReader(open(path)))[-1].get("diag") or "{}"


def jload(path):
    return json.load(open(path)) if os.path.exists(path) else None


def fmt(ev):
    if ev is None:
        return "n/a"
    lo, hi = ev["score_ci95"]
    return f"{ev['score']:.3f} [{lo:.3f}, {hi:.3f}]"


def auc(g, s, budget):
    if g[-1] < budget:
        return None
    gg = np.concatenate([[0], g]) if g[0] > 0 else g
    ss = np.concatenate([[s[0]], s]) if g[0] > 0 else s
    return float(np.trapezoid(ss, gg) / gg[-1])


def first_reach(g, s, th):
    hit = np.flatnonzero(s >= th)
    return int(g[hit[0]]) if len(hit) else None


def at_games(g, s, target):
    """Curve point at the first checkpoint at or after `target` games."""
    i = np.searchsorted(g, target)
    return (int(g[i]), float(s[i])) if i < len(g) else (None, None)


def gain_metric(g, s, budget, finished=False):
    """Mean of the curve points nearest 90/95/100% minus mean of those nearest 60/65/70%."""
    def near(frac):
        return float(s[np.argmin(np.abs(g - frac * budget))])
    if g[-1] >= 0.999 * budget:
        return float(np.mean([near(f) for f in (0.9, 0.95, 1.0)]) - np.mean([near(f) for f in (0.6, 0.65, 0.7)]))
    if not finished:
        return None
    # amendment 3: run stopped by the time cap; last three curve points minus the three
    # points 30% of the budget earlier
    last3 = s[-3:]
    # amendment 5: if the comparison points would fall before game 0 (the run reached less
    # than 30% of its budget plus the spacing of its last points), the gain is not computable
    if g[-3] - 0.3 * budget < 0:
        return "n/c"
    earlier = [float(s[np.argmin(np.abs(g - (x - 0.3 * budget)))]) for x in g[-3:]]
    return float(np.mean(last3) - np.mean(earlier))


# ---------------------------------------------------------------- 1. larger budget
def part1(out, S):
    out.append("## 1. Larger budget\n")
    out.append("Final score against SimpleAgent (2,000 deals, seats swapped, 95% CI); the curve point at "
               "400,000 games (500 deals); last night's 400,000-game final score of the same learner "
               "and seed; and the preregistered gain (mean of the curve points at 90, 95, 100% of the "
               "budget minus the mean of those at 60, 65, 70%; for a run stopped by the 9 h cap, "
               "amendment 3: the mean of its last three curve points minus the mean of the three "
               "points 600,000 games earlier). Games: the games trained when the final evaluation "
               "was made.\n")
    S["budget"] = {}
    for tag, old, budget in (("dmc4m", "dmc", 4_000_000), ("nfsp2m", "nfsp", 2_000_000)):
        out.append("| Run | Seed | Games | Final score [95% CI] | Curve at 400k | Last night's final (400k) | Gain | Games/s |")
        out.append("|---|---|---|---|---|---|---|---|")
        gains = []
        not_computable = False
        for s in SEEDS:
            lg = read_log(f"{RES}/runs/n2_{tag}_s{s}/train_log.csv")
            fe = jload(f"{RES}/runs/n2_{tag}_s{s}/final_eval.json")
            ofe = jload(f"{OLD}/{old}_s{s}/final_eval.json")
            if lg is None:
                out.append(f"| {LABEL[tag]} | {s} | not started | | | | | |")
                continue
            g400, s400 = at_games(lg["games"], lg["score"], 400_000)
            gm = gain_metric(lg["games"], lg["score"], budget, finished=fe is not None or STOPPED)
            gains.append(gm)
            if gm == "n/c":
                gm = None
                not_computable = True
            gps = lg["games"][-1] / lg["train_seconds"][-1] if lg["train_seconds"][-1] > 0 else float("nan")
            S["budget"][f"{tag}_s{s}"] = {"games": int(lg["games"][-1]), "final": fe and fe["score"],
                                          "final_ci": fe and fe["score_ci95"], "curve_400k": s400,
                                          "old_final": ofe and ofe["score"], "gain": gm}
            games = fe["games_trained"] if fe else int(lg["games"][-1])
            S["budget"][f"{tag}_s{s}"]["games"] = games
            S["budget"][f"{tag}_s{s}"]["last_curve_games"] = int(lg["games"][-1])
            eps = json.loads(rows_diag(f"{RES}/runs/n2_{tag}_s{s}/train_log.csv")).get("epsilon")
            S["budget"][f"{tag}_s{s}"]["last_curve_epsilon"] = eps
            note = ("" if fe and games >= budget else
                    " (stopped by the 9 h cap, amendment 3)" if fe else
                    " (stopped early, amendment 4)" if STOPPED else " (running)")
            out.append(f"| {LABEL[tag]} | {s} | {games:,}{note} | {fmt(fe)} | "
                       f"{'' if s400 is None else f'{s400:.3f} ({g400:,})'} | {fmt(ofe)} | "
                       f"{('n/c' if not_computable else '') if gm is None else f'{gm:+.3f}'} | {gps:.0f} |")
        if not_computable:
            v = "not computable (stopped before 30% of the budget, amendment 5)"
        elif len(gains) == 3 and all(x is not None for x in gains):
            v = ("levelled off" if all(x < 0.02 for x in gains) else
                 "still improving" if all(x > 0.02 for x in gains) else "mixed")
        else:
            v = "not finished"
        S["budget"][f"{tag}_verdict"] = v
        out.append(f"\n{LABEL[tag]}: preregistered reading **{v}**.\n")
    # NFSP components on deals 0..1999
    out.append("\nNFSP components (secondary metric), final networks, deals 0 to 1,999:\n")
    out.append("| Network | Average policy sampled | Average policy greedy | Best response greedy |")
    out.append("|---|---|---|---|")
    S["nfsp_components"] = {}
    for t in [f"nfsp_s{s}" for s in SEEDS] + [f"nfsp2m_s{s}" for s in SEEDS]:
        c = jload(f"{RES}/nfsp_components/{t}.json")
        if c is None:
            continue
        S["nfsp_components"][t] = {k: c[k]["score"] for k in ("average_sampled", "average_greedy", "best_response_greedy")}
        out.append(f"| {t} ({c['games']:,} games) | {fmt(c['average_sampled'])} | {fmt(c['average_greedy'])} | "
                   f"{fmt(c['best_response_greedy'])} |")
    out.append("")
    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (tag, old, budget) in zip(axes, (("dmc4m", "dmc", 4_000_000), ("nfsp2m", "nfsp", 2_000_000))):
        for s in SEEDS:
            lg = read_log(f"{RES}/runs/n2_{tag}_s{s}/train_log.csv")
            if lg is not None:
                ax.plot(lg["games"], lg["score"], color=COLOR[tag], alpha=0.85, lw=1.4,
                        label=f"{LABEL[tag]}" if s == 1 else None)
            ol = read_log(f"{OLD}/{old}_s{s}/train_log.csv")
            if ol is not None:
                ax.plot(ol["games"], ol["score"], color="#555555", alpha=0.7, lw=1, ls="--",
                        label="last night (400k)" if s == 1 else None)
        ax.axhline(0.5, color="#999999", lw=0.8)
        ax.set_xscale("symlog", linthresh=10_000)
        ax.set_xlim(left=0)
        ax.set_xlabel("games played (symlog axis)")
        ax.set_ylabel("score vs SimpleAgent (500 deals)")
        ax.set_title(LABEL[tag])
        ax.set_ylim(0, 0.9)
        ax.legend(loc="upper left", frameon=False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{FIG}/budget_curves.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 2. best responses
def status_unfinished(lg):
    games = f"{int(lg['games'][-1]):,} games"
    if STOPPED:
        return f"stopped early, amendment 4 ({games}, last curve point {float(lg['score'][-1]):.3f})"
    return f"running ({games})"


def part2_br(out, S, prefix="br", budget=400_000):
    key = prefix
    if prefix == "br":
        out.append("## 2a. Best responses (400,000 games, preregistered)\n")
    else:
        out.append("## 2a'. Best responses (2,000,000 games, amendment 2)\n")
    out.append(f"A fresh PPO network trained for {budget:,} games against each frozen target, then "
               "evaluated against it on 2,000 deals (seats swapped). Sampled is the primary score; a "
               "target is exploitable if the CI lower bound is above 0.5. The score at 40,000 games is "
               "the best response's curve point there (500 deals).\n")
    out.append(f"| Target | Seed | Best response sampled [95% CI] | Greedy [95% CI] | Curve at 40k | Curve at {budget // 2000}k | Exploitable |")
    out.append("|---|---|---|---|---|---|---|")
    S[key] = {}
    for pre in ORDER:
        vals, unf = [], []
        for s in SEEDS:
            tag = "simple_s%d" % s if pre == "simple" else f"{pre}_s{s}"
            d = f"{RES}/runs/{prefix}_{tag}"
            fe = jload(f"{d}/final_eval.json")
            lg = read_log(f"{d}/train_log.csv")
            if fe is None and lg is None:
                continue
            c40 = at_games(lg["games"], lg["score"], 40_000)[1] if lg is not None else None
            c200 = at_games(lg["games"], lg["score"], budget // 2)[1] if lg is not None else None
            if fe:
                ex = "yes" if fe["sampled"]["score_ci95"][0] > 0.5 else ("no" if fe["sampled"]["score_ci95"][1] < 0.5 else "not decided")
                vals.append(fe["sampled"]["score"])
                S[key][tag] = {"sampled": fe["sampled"]["score"], "sampled_ci": fe["sampled"]["score_ci95"],
                                "greedy": fe["greedy"]["score"], "greedy_ci": fe["greedy"]["score_ci95"]}
            out.append(f"| {LABEL[pre]} | {s} | {fmt(fe and fe['sampled'])} | {fmt(fe and fe['greedy'])} | "
                       f"{'' if c40 is None else f'{c40:.3f}'} | {'' if c200 is None else f'{c200:.3f}'} | "
                       f"{ex if fe else status_unfinished(lg)} |")
            if not fe and lg is not None:
                S.setdefault(f"{key}_unfinished", {})[tag] = {
                    "games": int(lg["games"][-1]), "last_curve": float(lg["score"][-1])}
                unf.append(float(lg["score"][-1]))
        if vals:
            S[key][f"{pre}_mean"] = float(np.mean(vals))
        if unf:
            S.setdefault(f"{key}_unfinished", {})[f"{pre}_mean_last_curve"] = float(np.mean(unf))
    out.append("\nMean best-response score (sampled) per target, over the seeds that finished:\n")
    out.append("| Target | Mean | Seeds |")
    out.append("|---|---|---|")
    for pre in ORDER:
        if f"{pre}_mean" in S[key]:
            n = sum(1 for s in SEEDS if (f"simple_s{s}" if pre == "simple" else f"{pre}_s{s}") in S[key])
            out.append(f"| {LABEL[pre]} | {S[key][f'{pre}_mean']:.3f} | {n} |")
    out.append("")
    U = S.get(f"{key}_unfinished", {})
    if any(k.endswith("_mean_last_curve") for k in U):
        out.append("Unfinished best responses (" + ("stopped early, amendment 4" if STOPPED else "still running")
                   + "): games reached and last curve point (500 deals, no final evaluation). "
                   "Not comparable with a final score; reported as unfinished.\n")
        out.append("| Target | Games reached (per seed) | Last curve point (per seed) | Mean last curve point |")
        out.append("|---|---|---|---|")
        for pre in ORDER:
            if f"{pre}_mean_last_curve" in U:
                tags = [f"{pre}_s{s}" for s in SEEDS if f"{pre}_s{s}" in U]
                games = ", ".join("{:,}".format(U[t]["games"]) for t in tags)
                curves = ", ".join("{:.3f}".format(U[t]["last_curve"]) for t in tags)
                mean = U[pre + "_mean_last_curve"]
                out.append(f"| {LABEL[pre]} | {games} | {curves} | {mean:.3f} |")
        out.append("")
    # figure: per target, the three seeds' scores with CIs
    pres = [p for p in ORDER if f"{p}_mean" in S[key]]
    if pres:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for i, p in enumerate(pres):
            for j, s in enumerate(SEEDS):
                tag = f"simple_s{s}" if p == "simple" else f"{p}_s{s}"
                if tag in S[key]:
                    r = S[key][tag]
                    x = i + (j - 1) * 0.18
                    ax.errorbar(x, r["sampled"], yerr=[[r["sampled"] - r["sampled_ci"][0]], [r["sampled_ci"][1] - r["sampled"]]],
                                fmt="o", color="#2a78d6", ms=4, capsize=2)
        ax.axhline(0.5, color="#999999", lw=0.8)
        ax.set_xticks(range(len(pres)))
        ax.set_xticklabels([LABEL[p] for p in pres], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("best response's score vs target")
        ax.set_title(f"Fresh PPO best response ({budget:,} games) against each frozen target; dots are seeds, bars 95% CI",
                     fontsize=9)
        ax.grid(alpha=0.25, axis="y")
        fig.tight_layout()
        fig.savefig(f"{FIG}/{prefix}_best_response.png", dpi=130)
        plt.close(fig)


def br_curves():
    """Learning curves of the best responses (400k and 2M) per target, seeds as thin lines."""
    pres = [p for p in ORDER if glob.glob(f"{RES}/runs/br_{'simple' if p == 'simple' else p}_s*")
            or glob.glob(f"{RES}/runs/br2m_{p}_s*")]
    if not pres:
        return
    ncol = 4
    nrow = math.ceil(len(pres) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, p in zip(axes, pres):
        for prefix, col, lab in (("br2m", "#2a78d6", "2M budget"), ("br", "#eb6834", "400k budget")):
            for j, s in enumerate(SEEDS):
                lg = read_log(f"{RES}/runs/{prefix}_{p}_s{s}/train_log.csv")
                if lg is not None:
                    ax.plot(lg["games"] / 1e6, lg["score"], color=col, lw=1.2, alpha=0.85,
                            label=lab if j == 0 else None)
        ax.axhline(0.5, color="#999999", lw=0.8)
        ax.set_title(LABEL[p], fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1)
    for ax in axes[len(pres):]:
        ax.axis("off")
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel("best-response games (millions)", fontsize=8)
    for i in range(nrow):
        axes[i * ncol].set_ylabel("score vs target", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("Best-response learning curves against each frozen target (500 deals per point; one line per seed)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{FIG}/br_curves.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 2b. cross-play
def load_xp():
    X = {}
    for f in glob.glob(f"{RES}/crossplay/*.json"):
        a, b = os.path.basename(f)[:-5].split("__vs__")
        d = json.load(open(f))
        X[(a, b)] = d
    return X


def pair_score(X, a, b):
    """A's score against B (either file direction)."""
    if (a, b) in X:
        d = X[(a, b)]
        return d["score"], d["score_ci95"]
    if (b, a) in X:
        d = X[(b, a)]
        return 1 - d["score"], [1 - d["score_ci95"][1], 1 - d["score_ci95"][0]]
    return None, None


def part2_xp(out, S):
    X = load_xp()
    out.append("## 2b. Cross-play\n")
    out.append("Every final network against every final network of a different learner or mode, 2,000 "
               "deals each, seats swapped. Cell: the row's mean score over the seed pairings against "
               "the column (in brackets the number of pairings). Verdict per pair of learners: the row "
               "beats the column if every pairing's CI lower bound is above 0.5, loses if every upper "
               "bound is below 0.5.\n")
    pres = [p for p in ORDER if p != "simple" and any(k[0].startswith(p + "_") or k[1].startswith(p + "_") for k in X)]
    M = np.full((len(pres), len(pres)), np.nan)
    verdicts = {}
    rows = []
    for i, p in enumerate(pres):
        for j, q in enumerate(pres):
            if p == q:
                continue
            sc, beats, loses, n = [], True, True, 0
            for s, t in itertools.product(SEEDS, SEEDS):
                v, ci = pair_score(X, f"{p}_s{s}", f"{q}_s{t}")
                if v is None:
                    continue
                n += 1
                sc.append(v)
                beats &= ci[0] > 0.5
                loses &= ci[1] < 0.5
            if n:
                M[i, j] = np.mean(sc)
                verdicts[(p, q)] = ("beats" if beats else "loses to" if loses else "not decided", n)
    out.append("| Row vs column | " + " | ".join(LABEL[q] for q in pres) + " |")
    out.append("|---|" + "---|" * len(pres))
    for i, p in enumerate(pres):
        cells = []
        for j, q in enumerate(pres):
            if np.isnan(M[i, j]):
                cells.append("")
            else:
                v, n = verdicts[(p, q)]
                mark = {"beats": " (W)", "loses to": " (L)", "not decided": ""}[v]
                cells.append(f"{M[i, j]:.2f}{mark} ({n})")
        rows.append(f"| {LABEL[p]} | " + " | ".join(cells) + " |")
    out.extend(rows)
    out.append("\n(W): the row beats the column on every seed pairing; (L): loses on every pairing.\n")
    # overall mean against the pool
    out.append("Mean score of each learner against all other entrants in the pool (description, depends on the pool):\n")
    out.append("| Entrant | Mean score vs pool | Opponent entrants |")
    out.append("|---|---|---|")
    S["xp"] = {"matrix": {f"{p}|{q}": (None if np.isnan(M[i, j]) else float(M[i, j]))
                          for i, p in enumerate(pres) for j, q in enumerate(pres)},
               "verdicts": {f"{p}|{q}": v[0] for (p, q), v in verdicts.items()}}
    means = []
    for i, p in enumerate(pres):
        m = np.nanmean(M[i]) if np.any(~np.isnan(M[i])) else np.nan
        means.append((m, p, int(np.sum(~np.isnan(M[i])))))
    for m, p, n in sorted(means, reverse=True):
        out.append(f"| {LABEL[p]} | {m:.3f} | {n} |")
    out.append("")
    if len(pres) > 1:
        fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(pres), 0.8 + 0.6 * len(pres)))
        im = ax.imshow(M, cmap="RdBu", vmin=0, vmax=1)
        for i in range(len(pres)):
            for j in range(len(pres)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(M[i, j] - 0.5) > 0.3 else "black")
        ax.set_xticks(range(len(pres)))
        ax.set_yticks(range(len(pres)))
        ax.set_xticklabels([LABEL[p] for p in pres], rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([LABEL[p] for p in pres], fontsize=7)
        ax.set_title("Row's mean score against column (2,000 deals per seed pairing)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.tight_layout()
        fig.savefig(f"{FIG}/crossplay.png", dpi=130)
        plt.close(fig)


# ---------------------------------------------------------------- 3. greedy
def part3(out, S):
    X = load_xp()
    out.append("## 3. Greedy against sampled\n")
    out.append("Against SimpleAgent on deals 0 to 1,999, both evaluated tonight on the same machine. "
               "Difference = greedy minus sampled, paired per deal pair, with its 95% CI.\n")
    out.append("| Learner | Seed | Sampled [95% CI] | Greedy [95% CI] | Greedy minus sampled [95% CI] |")
    out.append("|---|---|---|---|---|")
    S["greedy"] = {}
    for base in ("ppo", "bcppo", "ppohist"):
        signs = []
        for s in SEEDS:
            a = X.get((f"{base}_s{s}", "simple"))
            b = X.get((f"{base}greedy_s{s}", "simple"))
            if a is None or b is None:
                continue
            ra = np.array(a["a_results"]).reshape(-1, 2).mean(1)
            rb = np.array(b["a_results"]).reshape(-1, 2).mean(1)
            d = rb - ra
            m, h = float(d.mean()), 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d))
            signs.append("up" if m - h > 0 else "down" if m + h < 0 else "nd")
            S["greedy"][f"{base}_s{s}"] = {"sampled": a["score"], "greedy": b["score"], "diff": m, "diff_ci": [m - h, m + h]}
            out.append(f"| {LABEL[base].split(' (')[0]} | {s} | {fmt(a)} | {fmt(b)} | {m:+.3f} [{m - h:+.3f}, {m + h:+.3f}] |")
        if len(signs) == 3:
            v = "greedy is better" if all(x == "up" for x in signs) else "greedy is worse" if all(x == "down" for x in signs) else "not decided"
            S["greedy"][f"{base}_verdict"] = v
            out.append(f"| {LABEL[base].split(' (')[0]} | verdict | | | **{v}** |")
    out.append("")


# ---------------------------------------------------------------- 4. history
def part4(out, S):
    out.append("## 4. Move history\n")
    out.append("400,000 games, 3 seeds; history runs from tonight, no-history runs from last night "
               "(`results/learners/`). AUC: mean curve score over 0 to 400,000 games.\n")
    out.append("| Learner | Seed | Final score [95% CI] | AUC | Games to 0.3 / 0.4 / 0.5 | Games/s |")
    out.append("|---|---|---|---|---|---|")
    S["hist"] = {}
    for base, tag in (("ppo", "ppohist"), ("dmc", "dmchist")):
        for kind, path in ((base, OLD + "/{b}_s{s}"), (tag, RES + "/runs/n2_{b}_s{s}")):
            for s in SEEDS:
                d = path.format(b=kind, s=s)
                lg = read_log(f"{d}/train_log.csv")
                fe = jload(f"{d}/final_eval.json")
                if lg is None:
                    continue
                a = auc(lg["games"], lg["score"], 400_000)
                th = " / ".join(f"{first_reach(lg['games'], lg['score'], t):,}" if first_reach(lg['games'], lg['score'], t) is not None else "never"
                                for t in (0.3, 0.4, 0.5))
                gps = lg["games"][-1] / lg["train_seconds"][-1] if lg["train_seconds"][-1] > 0 else float("nan")
                S["hist"][f"{kind}_s{s}"] = {"final": fe and fe["score"], "ci": fe and fe["score_ci95"], "auc": a}
                out.append(f"| {LABEL.get(kind, kind).split(' (')[0]} | {s} | {fmt(fe)}{'' if fe else ' (running, ' + str(lg['games'][-1]) + ')'} | "
                           f"{'' if a is None else f'{a:.3f}'} | {th} | {gps:.0f} |")
        nh = [S["hist"].get(f"{base}_s{s}", {}).get("final") for s in SEEDS]
        hh = [S["hist"].get(f"{tag}_s{s}", {}).get("ci") for s in SEEDS]
        if all(x is not None for x in nh) and all(x is not None for x in hh):
            m = float(np.mean(nh))
            v = ("history helps" if all(c[0] > m for c in hh) else
                 "history hurts" if all(c[1] < m for c in hh) else "no clear difference")
            S["hist"][f"{tag}_verdict"] = v
            out.append(f"| {LABEL[tag].split(' (')[0]} | verdict (no-history mean {m:.3f}) | **{v}** | | | |")
    out.append("")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (base, tag) in zip(axes, (("ppo", "ppohist"), ("dmc", "dmchist"))):
        for kind, path, col, ls in ((base, OLD + "/{b}_s{s}", "#555555", "--"), (tag, RES + "/runs/n2_{b}_s{s}", COLOR[tag], "-")):
            for s in SEEDS:
                lg = read_log(path.format(b=kind, s=s) + "/train_log.csv")
                if lg is not None:
                    ax.plot(lg["games"], lg["score"], color=col, ls=ls, lw=1.3, alpha=0.85,
                            label=("with history" if kind == tag else "no history (last night)") if s == 1 else None)
        ax.axhline(0.5, color="#999999", lw=0.8)
        ax.set_title(LABEL[base].split(" (")[0])
        ax.set_xlabel("games played")
        ax.set_ylabel("score vs SimpleAgent (500 deals)")
        ax.set_ylim(0, 0.85)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/history_curves.png", dpi=130)
    plt.close(fig)


# amendment 4: if access to the compute machine is lost for good, runs without a final eval
# are read as stopped early (pass --stopped)
STOPPED = "--stopped" in sys.argv


def main():
    if "--collect" in sys.argv:
        collect()
    os.makedirs(FIG, exist_ok=True)
    out = ["# Night 2 results summary", "",
           "Generated by `scripts/analyze_night2.py` from the files under `results/night2/` and "
           "`results/learners/`. Plan: `docs/research/night2/preregistration.md`.", ""]
    S = {}
    part1(out, S)
    part2_br(out, S)
    part2_br(out, S, "br2m", 2_000_000)
    br_curves()
    part2_xp(out, S)
    part3(out, S)
    part4(out, S)
    open(f"{RES}/summary.md", "w").write("\n".join(out) + "\n")
    json.dump(S, open(f"{RES}/summary.json", "w"), indent=1, default=float)
    print("\n".join(out))


if __name__ == "__main__":
    main()
