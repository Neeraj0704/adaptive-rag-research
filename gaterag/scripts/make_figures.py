"""Report figures (Phases 1-2), all computed from results/ -> results/figures/report_*.png

Usage: python scripts/make_figures.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaterag.config import RESULTS_DIR

FIG = RESULTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DS = ["hotpotqa", "2wikimqa", "musique", "popqa"]
DSL = {"hotpotqa": "HotpotQA", "2wikimqa": "2WikiMQA", "musique": "MuSiQue", "popqa": "PopQA"}

# validated categorical palette (light mode), fixed role -> colour
C = {"ircot": "#4a4a4a", "title": "#257de0", "text": "#f47230", "off": "#00b894",
     "oner": "#9e9e9e", "flare": "#ee7fac", "selfrag": "#6a4ce2", "nor": "#d0d0d0"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = {"ircot": "IRCoT", "gaterag__t25": "Gate t25 (title)", "gaterag__t50": "Gate t50 (title)",
        "gaterag__t75": "Gate t75 (title)", "gaterag__x50": "Gate x50 (text)", "gaterag__o50": "Gate o50 (no entity)",
        "oner": "OneR", "flare": "FLARE-style", "selfrag": "Self-RAG 7B", "nor": "No retrieval"}
COL = {"ircot": C["ircot"], "gaterag__t25": C["title"], "gaterag__t50": C["title"], "gaterag__t75": C["title"],
       "gaterag__x50": C["text"], "gaterag__o50": C["off"], "oner": C["oner"], "flare": C["flare"],
       "selfrag": C["selfrag"], "nor": C["nor"]}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(split, ds, name):
    f = RESULTS_DIR / split / ds / f"{name}.jsonl"
    return [json.loads(l) for l in open(f) if l.strip()] if f.exists() else []


def mean(rs, k, sc=1.0):
    v = [r[k] for r in rs if r.get(k) is not None]
    return float(np.mean(v)) * sc if v else np.nan


def paired(a, b, n=5000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])


def save(fig, name):
    fig.savefig(FIG / f"report_{name}.png", facecolor="white")
    plt.close(fig)
    print("wrote", f"report_{name}.png")


# ---------------------------------------------------------------- 1. Phase 1 cost vs quality bars
def fig_phase1():
    meths = ["nor", "oner", "ircot", "flare", "selfrag"]
    rows = []
    for ds in DS:
        for m in meths:
            rs = load("test", ds, m)
            rows.append({"ds": ds, "m": m, "F1": mean(rs, "f1", 100), "Recall": mean(rs, "recall", 100),
                         "searches": mean(rs, "n_searches"), "tokens": mean(rs, "total_tokens") / 1000,
                         "latency": mean(rs, "latency")})
    df = pd.DataFrame(rows)
    panels = [("F1", "Answer F1"), ("Recall", "Gold-paragraph recall (%)"), ("searches", "Searches per question"),
              ("tokens", "Tokens per question (thousands)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    x = np.arange(len(DS))
    w = 0.16
    for ax, (k, lab) in zip(axes.flat, panels):
        for i, m in enumerate(meths):
            if k == "Recall" and m == "nor":
                continue
            v = [df[(df.ds == d) & (df.m == m)][k].iloc[0] for d in DS]
            ax.bar(x + (i - 2) * w, v, w * 0.88, color=COL[m], label=NAME[m])
        ax.set_xticks(x, [DSL[d] for d in DS])
        ax.set_title(lab, loc="left")
        ax.grid(axis="x", visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Phase 1: IRCoT buys recall with 3.5-4.6 searches and 3-4x the tokens of one-shot retrieval",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, "phase1_quality_cost")


# ---------------------------------------------------------------- 2. signal quality: entity check
def fig_signals():
    sa = json.loads((RESULTS_DIR / "phase2" / "signal_analysis.json").read_text())
    keys = DS + ["ALL"]
    labs = [DSL.get(k, "All datasets") for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    x = np.arange(len(keys))
    w = 0.2
    series = [("useful|new_ent_text", "Text check fires", C["text"], 1.0),
              ("useful|no_new_ent_text", "Text check silent", C["text"], 0.35),
              ("useful|new_ent_title", "Title check fires", C["title"], 1.0),
              ("useful|no_new_ent_title", "Title check silent", C["title"], 0.35)]
    for i, (k, lab, c, a) in enumerate(series):
        v = [sa[d][k] * 100 for d in keys]
        ax.bar(x + (i - 1.5) * w, v, w * 0.88, color=c, alpha=a, label=lab)
    ax.set_xticks(x, labs)
    ax.set_ylabel("Searches that found new gold evidence (%)")
    ax.set_title("Only the title check separates useful searches", loc="left")
    ax.legend(ncol=4, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    w = 0.26
    for i, (k, lab, c) in enumerate([("auc_top1", "top-1", "#4a4a4a"), ("auc_gap", "gap", "#9e9e9e"),
                                     ("auc_coverage", "coverage (not used by v1)", "#d0d0d0")]):
        ax.bar(x + (i - 1) * w, [sa[d][k] for d in keys], w * 0.88, color=c, label=lab)
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.text(len(keys) - 0.5, 0.515, "no signal", ha="right", fontsize=8.5, color=INK2)
    ax.set_xticks(x, labs, fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC (useful vs wasted search)")
    ax.set_title("Score signals: strong on PopQA, ~0.5 on multi-hop", loc="left")
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "signal_quality")


# ---------------------------------------------------------------- 3. mean trade-off
def fig_tradeoff():
    names = ["ircot", "gaterag__t75", "gaterag__t50", "gaterag__t25", "gaterag__x50", "gaterag__o50", "flare", "oner"]
    agg = {}
    for n in names:
        per = [load("test", d, n) for d in DS]
        agg[n] = {k: np.mean([mean(rs, k, s) for rs in per]) for k, s in
                  [("f1", 100), ("recall", 100), ("n_searches", 1), ("total_tokens", 1), ("latency", 1)]}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, k, lab in [(axes[0], "recall", "Gold-paragraph recall (%), mean of 4 datasets"),
                       (axes[1], "f1", "Answer F1, mean of 4 datasets")]:
        curve = ["gaterag__t25", "gaterag__t50", "gaterag__t75", "ircot"]
        ax.plot([agg[n]["n_searches"] for n in curve], [agg[n][k] for n in curve], "-", color=C["title"], lw=2,
                alpha=0.55, zorder=1)
        for n in names:
            mk = {"gaterag__x50": "s", "gaterag__o50": "^"}.get(n, "o")
            ax.scatter(agg[n]["n_searches"], agg[n][k], s=70, marker=mk, color=COL[n], zorder=3,
                       edgecolor="white", linewidth=1.5)
            off = ({"gaterag__t50": (0, 9), "gaterag__t75": (0, -15), "gaterag__t25": (-8, -14), "ircot": (0, 9)}
                   if k == "recall" else
                   {"gaterag__t50": (0, -15), "gaterag__t75": (0, 9), "gaterag__t25": (0, 9), "ircot": (-8, 9)}
                   ).get(n, {"flare": (8, -4), "gaterag__x50": (8, 2), "gaterag__o50": (8, -4), "oner": (8, -4)}.get(n, (6, 4)))
            ax.annotate(NAME[n].replace("Gate ", ""), (agg[n]["n_searches"], agg[n][k]), textcoords="offset points",
                        xytext=off, fontsize=8.5, color=INK,
                        ha="center" if off[0] == 0 else ("right" if off[0] < 0 else "left"))
        ax.set_xlabel("Searches per question (mean of 4 datasets)")
        ax.set_title(lab, loc="left")
        ax.set_xlim(0.6, 4.4)
    axes[0].set_ylim(78, 89)
    fig.suptitle("The title gate keeps IRCoT's recall with 23% fewer searches; the cheaper gates give up 5-7 recall points",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "tradeoff_mean")
    return agg


# ---------------------------------------------------------------- 4. forest plot vs IRCoT
def fig_forest():
    gates = ["gaterag__t25", "gaterag__t50", "gaterag__x50", "gaterag__o50"]
    rows = []
    for d in DS:
        base = {r["qid"]: r for r in load("test", d, "ircot")}
        for g in gates:
            oth = {r["qid"]: r for r in load("test", d, g)}
            q = sorted(set(base) & set(oth))
            row = {"ds": d, "g": g}
            for k in ("f1", "recall", "n_searches"):
                pr = [(base[i][k], oth[i][k]) for i in q if base[i].get(k) is not None and oth[i].get(k) is not None]
                sc = 1 if k == "n_searches" else 100
                row[k] = paired([a * sc for a, _ in pr], [b * sc for _, b in pr])
            rows.append(row)
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2), sharey=True)
    ylabels, ys = [], []
    y = 0
    for d in DS:
        for g in gates:
            ys.append(y)
            ylabels.append(f"{DSL[d]} · {NAME[g].replace('Gate ', '')}")
            y -= 1
        y -= 0.8
    for ax, k, lab in [(axes[0], "f1", "Δ Answer F1 vs IRCoT"), (axes[1], "recall", "Δ Gold recall vs IRCoT (points)"),
                       (axes[2], "n_searches", "Δ Searches per question vs IRCoT")]:
        for yy, r in zip(ys, rows):
            m, lo, hi = r[k]
            sig = lo > 0 or hi < 0
            c = COL[r["g"]]
            ax.plot([lo, hi], [yy, yy], color=c, lw=2, alpha=0.9 if sig else 0.45, solid_capstyle="round")
            ax.scatter(m, yy, s=46, color=c if sig else "white", edgecolor=c, linewidth=1.6, zorder=3)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(lab, loc="left", fontsize=10.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, ylabels, fontsize=8.5)
    for yy, lab in zip(ys, ylabels):
        pass
    fig.text(0.01, 0.005, "Dot = mean paired difference on the same 100 questions; bar = 95% paired-bootstrap CI. "
             "Filled dot = CI excludes 0. Blue = title check, orange = text check, aqua = no entity check.",
             fontsize=8.5, color=INK2)
    fig.suptitle("Against IRCoT, title gates cut searches with no significant F1 or recall loss; text/no-entity gates lose recall",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "paired_forest")


# ---------------------------------------------------------------- 5. useful vs wasted searches + decisions
def fig_searches():
    names = ["ircot", "gaterag__t75", "gaterag__t50", "gaterag__t25", "gaterag__x50", "gaterag__o50"]
    use = {n: Counter() for n in names}
    reasons = {n: Counter() for n in names[1:]}
    for n in names:
        for d in DS[:3]:
            for r in load("test", d, n):
                for s in r["steps"]:
                    if s.get("action") == "search" and s.get("useful") is not None:
                        use[n][bool(s["useful"])] += 1
        if n != "ircot":
            for d in DS:
                for r in load("test", d, n):
                    for s in r["steps"]:
                        if "reason" in s:
                            reasons[n][s["reason"]] += 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    yy = np.arange(len(names))[::-1]
    for y, n in zip(yy, names):
        u, w = use[n][True], use[n][False]
        ax.barh(y, u, 0.62, color=C["title"], label="useful (found new gold paragraph)" if n == "ircot" else None)
        ax.barh(y, w, 0.62, left=u + 6, color="#c9c9c9", label="wasted" if n == "ircot" else None)
        ax.text(u + w + 16, y, f"{u} useful · {w} wasted", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(yy, [NAME[n] for n in names])
    ax.set_xlim(0, 1250)
    ax.set_xlabel("Follow-up searches on the 3 multi-hop test sets (300 questions)")
    ax.set_title("Title gates keep 85-94% of useful searches", loc="left", fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    order = [("new_entity", "search: new entity", C["title"]), ("low_top1", "search: low top-1", "#4a4a4a"),
             ("small_gap", "search: small gap", "#9e9e9e"), ("evidence_strong", "skip: evidence strong", "#c9c9c9")]
    g = names[1:]
    yy = np.arange(len(g))[::-1]
    for y, n in zip(yy, g):
        tot = sum(reasons[n].values())
        left = 0
        for k, lab, c in order:
            v = reasons[n][k] / tot * 100
            if v > 0:
                ax.barh(y, v - 0.6, 0.62, left=left, color=c, label=lab if n == g[0] else None)
                if v >= 9:
                    ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if c not in ("#c9c9c9", "#9e9e9e") else INK)
            left += v
    ax.set_yticks(yy, [NAME[n] for n in g])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of gate decisions, all 4 test sets (%)")
    ax.set_title("Why: the text check rarely fires; the title check often does", loc="left", fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    ax.grid(visible=False)
    fig.tight_layout()
    save(fig, "searches_and_decisions")


# ---------------------------------------------------------------- 6. per-dataset cost savings
def fig_savings():
    names = ["gaterag__t75", "gaterag__t50", "gaterag__t25", "gaterag__x50", "gaterag__o50"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    x = np.arange(len(DS))
    w = 0.16
    for ax, k, lab in [(axes[0], "n_searches", "Searches"), (axes[1], "total_tokens", "Tokens"),
                       (axes[2], "latency", "Latency")]:
        for i, n in enumerate(names):
            v = [(1 - mean(load("test", d, n), k) / mean(load("test", d, "ircot"), k)) * 100 for d in DS]
            alpha = {"gaterag__t75": 0.45, "gaterag__t50": 0.7, "gaterag__t25": 1.0}.get(n, 1.0)
            ax.bar(x + (i - 2) * w, v, w * 0.88, color=COL[n], alpha=alpha, label=NAME[n])
        ax.set_xticks(x, [DSL[d] for d in DS], fontsize=9)
        ax.set_title(f"{lab} saved vs IRCoT (%)", loc="left", fontsize=10.5)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
    fig.suptitle("Search savings are large; token and latency savings are smaller because generation dominates",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    save(fig, "cost_savings")


if __name__ == "__main__":
    fig_phase1()
    fig_signals()
    fig_tradeoff()
    fig_forest()
    fig_searches()
    fig_savings()
