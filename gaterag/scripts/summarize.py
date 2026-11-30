"""Aggregate result files into tables (CSV + Markdown) and accuracy-vs-cost plots.

Usage: python scripts/summarize.py [--split test]
Writes results/summary_<split>.csv, results/summary_<split>.md, results/figures/*.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaterag.config import RESULTS_DIR

ORDER = ["nor", "oner", "ircot", "flare", "selfrag", "gaterag"]
LABEL = {"nor": "NoR", "oner": "OneR", "ircot": "IRCoT", "flare": "FLARE-style", "selfrag": "Self-RAG 7B",
         "gaterag": "GateRAG v1"}
DS_LABEL = {"hotpotqa": "HotpotQA", "2wikimqa": "2WikiMQA", "musique": "MuSiQue", "popqa": "PopQA"}


def load(split):
    rows = []
    for f in sorted((RESULTS_DIR / split).glob("*/*.jsonl")):
        method, _, tag = f.stem.partition("__")
        if tag == "smoke":
            continue
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                r.update(dataset=f.parent.name, method=method, tag=tag)
                rows.append(r)
    return pd.DataFrame(rows)


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def aggregate(df):
    out = []
    for (ds, m, tag), g in df.groupby(["dataset", "method", "tag"]):
        lo, hi = boot_ci(g["f1"])
        rec = g["recall"].dropna()
        out.append({
            "dataset": ds, "method": m, "tag": tag, "n": len(g),
            "EM": g["em"].mean() * 100, "F1": g["f1"].mean() * 100, "F1_lo": lo * 100, "F1_hi": hi * 100,
            "Acc": g["acc"].mean() * 100, "Recall": rec.mean() * 100 if len(rec) else np.nan,
            "searches": g["n_searches"].mean(), "llm_calls": g["llm_calls"].mean(),
            "tokens": g["total_tokens"].mean(), "latency_s": g["latency"].mean(),
            "skip_rate": (g["n_skipped"].sum() / max(1, (g["n_skipped"] + g["n_searches"] - 1).sum()) * 100)
            if "n_skipped" in g and g["n_skipped"].notna().any() else np.nan,
        })
    s = pd.DataFrame(out)
    if s.empty:
        return s
    s["_o"] = s["method"].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    s["_d"] = s["dataset"].map({d: i for i, d in enumerate(DS_LABEL)}).fillna(99)
    return s.sort_values(["_d", "_o", "tag"]).drop(columns=["_o", "_d"])


def to_markdown(s):
    lines = []
    for ds, g in s.groupby("dataset", sort=False):
        lines += [f"\n### {DS_LABEL.get(ds, ds)}\n",
                  "| Method | n | EM | F1 (95% CI) | Acc | Recall | Searches/q | LLM calls/q | Tokens/q | Latency/q (s) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in g.iterrows():
            name = LABEL.get(r["method"], r["method"]) + (f" [{r['tag']}]" if r["tag"] else "")
            rec = "–" if np.isnan(r["Recall"]) else f"{r['Recall']:.1f}"
            lines.append(f"| {name} | {r['n']} | {r['EM']:.1f} | {r['F1']:.1f} ({r['F1_lo']:.1f}–{r['F1_hi']:.1f}) | "
                         f"{r['Acc']:.1f} | {rec} | {r['searches']:.2f} | {r['llm_calls']:.2f} | "
                         f"{r['tokens']:.0f} | {r['latency_s']:.1f} |")
    return "\n".join(lines) + "\n"


def plot(s, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = RESULTS_DIR / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    dss = [d for d in DS_LABEL if d in set(s["dataset"])]
    # same validated palette as scripts/make_figures.py: title gate blue, text gate orange, no-entity aqua
    colors = {"nor": "#d0d0d0", "oner": "#9e9e9e", "ircot": "#4a4a4a", "flare": "#ee7fac",
              "selfrag": "#6a4ce2", "gaterag": "#257de0"}
    tagcol = lambda tag: {"x": "#f47230", "o": "#00b894"}.get(tag[:1], colors["gaterag"]) if tag else colors["gaterag"]
    for xkey, xlabel, fname in [("searches", "Searches per question", "f1_vs_searches"),
                                ("latency_s", "Latency per question (s)", "f1_vs_latency"),
                                ("tokens", "Tokens per question", "f1_vs_tokens")]:
        ncol = 2 if len(dss) > 2 else len(dss)
        nrow = int(np.ceil(len(dss) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.6 * nrow), squeeze=False)
        # GateRAG tags: t* = title entity check, x* = text (slide-12) check, o* = no entity check
        marker = lambda tag: {"x": "s", "o": "^"}.get(tag[:1], "o") if tag else "o"
        for ax, ds in zip(axes.flat, dss):
            g = s[s["dataset"] == ds]
            curve = g[(g["method"] == "gaterag") & g["tag"].isin(["t25", "t50", "t75"])].sort_values(xkey)
            if len(curve) > 1:
                ax.plot(curve[xkey], curve["F1"], "-", color=colors["gaterag"], alpha=0.5, lw=1.2, zorder=1)
            for _, r in g.iterrows():
                c = tagcol(r["tag"]) if r["method"] == "gaterag" else colors.get(r["method"], "#000")
                ax.errorbar(r[xkey], r["F1"], yerr=[[r["F1"] - r["F1_lo"]], [r["F1_hi"] - r["F1"]]],
                            fmt=marker(r["tag"]) if r["method"] == "gaterag" else "o", color=c, ms=7,
                            capsize=2, alpha=0.85, elinewidth=0.8)
                lab = r["tag"] if r["method"] == "gaterag" else LABEL.get(r["method"], r["method"])
                ax.annotate(lab, (r[xkey], r["F1"]), textcoords="offset points", xytext=(6, -3), fontsize=8.5,
                            color=c, fontweight="bold" if r["method"] in ("ircot", "gaterag") else None)
            ax.set_title(DS_LABEL.get(ds, ds))
            ax.margins(x=0.12, y=0.08)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Answer F1")
            ax.grid(alpha=0.25)
        for ax in list(axes.flat)[len(dss):]:
            ax.axis("off")
        if (s["method"] == "gaterag").any():
            fig.text(0.5, 0.005, "GateRAG v1: ● blue t25/t50/t75 = title entity check at the 25/50/75th "
                     "top-1 percentile (line = trade-off curve)   ■ orange x50 = text entity check (as proposed)   "
                     "▲ aqua o50 = no entity check", ha="center", fontsize=8.5, color="#191919")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(figdir / f"{fname}_{split}.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    df = load(a.split)
    if df.empty:
        print("no results yet")
        return
    s = aggregate(df)
    s.to_csv(RESULTS_DIR / f"summary_{a.split}.csv", index=False, float_format="%.3f")
    md = to_markdown(s)
    (RESULTS_DIR / f"summary_{a.split}.md").write_text(md)
    plot(s, a.split)
    print(md)


if __name__ == "__main__":
    main()
