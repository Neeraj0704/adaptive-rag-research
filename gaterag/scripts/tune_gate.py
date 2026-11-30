"""Phase 2: calibrate Gate v1 on the DEV split only.

  analyze  - read IRCoT dev traces (every follow-up search is logged with its gate
             signals and whether it found a new gold paragraph = "useful").
             Reports how well each signal separates useful from wasted searches
             (AUC, conditional rates) -> results/phase2/signal_analysis.{json,md} + figure.
  resolve  - turn percentile levels into per-dataset absolute thresholds.
             Similarity scales differ between corpora/indexes, so thresholds are set
             as percentiles of each index's own top-1 / gap distribution on dev.
             prints:  <tau_sim> <tau_gap>
  select   - pick the dev operating point: fewest searches whose mean dev F1 (over
             datasets) is within --tol of IRCoT's -> results/phase2/selected.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaterag.config import RESULTS_DIR

OUT = RESULTS_DIR / "phase2"
DS = ["hotpotqa", "2wikimqa", "musique", "popqa"]


def search_steps(ds):
    f = RESULTS_DIR / "dev" / ds / "ircot.jsonl"
    rows = []
    for l in open(f):
        r = json.loads(l)
        for s in r["steps"]:
            if "signals" in s and s.get("action") == "search":
                sig = s["signals"]
                rows.append({"dataset": ds, "qid": r["qid"], "step": s["step"], "top1": sig["top1"], "gap": sig["gap"],
                             "coverage": sig["coverage"], "n_ent": len(sig["entities"]),
                             "new_ent_text": bool(sig["new_ent_text"]), "new_ent_title": bool(sig["new_ent_title"]),
                             "useful": s.get("useful")})
    return pd.DataFrame(rows)


def auc(score, label):
    """P(score of a useful search > score of a wasted one); 0.5 = no signal."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([search_steps(d) for d in DS if (RESULTS_DIR / "dev" / d / "ircot.jsonl").exists()])
    df = df[df["useful"].notna()].copy()
    df["useful"] = df["useful"].astype(bool)
    res = {}
    for ds, g in list(df.groupby("dataset")) + [("ALL", df)]:
        r = {"n_searches": int(len(g)), "useful_rate": float(g["useful"].mean())}
        # gate's premise: HIGH top1/gap of the last search => next search less useful => AUC < 0.5
        for k in ("top1", "gap", "coverage"):
            r[f"auc_{k}"] = auc(g[k], g["useful"])
        for k in ("new_ent_text", "new_ent_title"):
            r[f"useful|{k}"] = float(g[g[k]]["useful"].mean()) if g[k].any() else float("nan")
            r[f"useful|no_{k}"] = float(g[~g[k]]["useful"].mean()) if (~g[k]).any() else float("nan")
            r[f"frac_{k}"] = float(g[k].mean())
        r["top1_pct"] = {p: float(np.percentile(g["top1"], p)) for p in (10, 25, 50, 75, 90)}
        r["gap_pct"] = {p: float(np.percentile(g["gap"], p)) for p in (10, 25, 50, 75, 90)}
        res[ds] = r
    (OUT / "signal_analysis.json").write_text(json.dumps(res, indent=1))

    lines = ["| Dataset | follow-up searches | useful | AUC top1 | AUC gap | AUC coverage | "
             "P(useful \\| new-ent text) / no | P(useful \\| new-ent title) / no |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds, r in res.items():
        lines.append(f"| {ds} | {r['n_searches']} | {r['useful_rate']:.2f} | {r['auc_top1']:.2f} | {r['auc_gap']:.2f} | "
                     f"{r['auc_coverage']:.2f} | {r['useful|new_ent_text']:.2f} / {r['useful|no_new_ent_text']:.2f} | "
                     f"{r['useful|new_ent_title']:.2f} / {r['useful|no_new_ent_title']:.2f} |")
    (OUT / "signal_analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, k in zip(axes, ("top1", "gap", "coverage")):
        v = df[[k, "useful"]].dropna()
        bins = np.linspace(v[k].min(), v[k].max(), 25)
        ax.hist(v[v.useful][k], bins=bins, alpha=0.6, label="useful search", color="#188038", density=True)
        ax.hist(v[~v.useful][k], bins=bins, alpha=0.6, label="wasted search", color="#d93025", density=True)
        ax.set_title(f"{k}  (AUC={res['ALL'][f'auc_{k}']:.2f})")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    (RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "figures" / "gate_signal_histograms.png", dpi=150)
    return res


def resolve(ds, q_sim, q_gap):
    df = search_steps(ds)
    tau_sim = float(np.percentile(df["top1"], q_sim))
    tau_gap = float(np.percentile(df["gap"], q_gap)) if q_gap > 0 else 0.0
    return tau_sim, tau_gap


def select(tol):
    from summarize import aggregate, load
    s = aggregate(load("dev"))
    s = s[s["dataset"].isin(DS)]
    base = s[(s.method == "ircot") & (s.tag == "")].set_index("dataset")
    cands = []
    for tag, g in s[s.method == "gaterag"].groupby("tag"):
        g = g.set_index("dataset")
        common = [d for d in base.index if d in g.index]
        if len(common) < len(base.index):
            continue
        cands.append({"tag": tag, "F1": g.loc[common, "F1"].mean(), "searches": g.loc[common, "searches"].mean(),
                      "ircot_F1": base.loc[common, "F1"].mean(), "ircot_searches": base.loc[common, "searches"].mean()})
    c = pd.DataFrame(cands)
    print(c.sort_values("searches").to_string(index=False))
    ok = c[c["F1"] >= c["ircot_F1"] - tol * 100]
    best = (ok if len(ok) else c.sort_values("F1", ascending=False).head(1)).sort_values("searches").iloc[0]
    sel = {"tag": best["tag"], "tol_f1_points": tol * 100, "table": cands}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selected.json").write_text(json.dumps(sel, indent=1))
    print("SELECTED", best["tag"])
    return best["tag"]


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("analyze")
    r = sub.add_parser("resolve")
    r.add_argument("--dataset", required=True)
    r.add_argument("--q_sim", type=float, required=True)
    r.add_argument("--q_gap", type=float, default=0)
    s = sub.add_parser("select")
    s.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()
    if a.cmd == "analyze":
        analyze()
    elif a.cmd == "resolve":
        print("%.4f %.4f" % resolve(a.dataset, a.q_sim, a.q_gap))
    else:
        select(a.tol)
