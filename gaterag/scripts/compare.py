"""Paired comparisons on the same questions (paired bootstrap, 95% CI).

Usage: python scripts/compare.py --split test --base ircot --others gaterag__x50 gaterag__t50 ...
Writes results/phase2/paired_<split>_vs_<base>.md (+ .json) and prints the table.
Metrics: F1, gold recall, searches, total tokens, latency. Difference = other - base.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaterag.config import RESULTS_DIR

DS = ["hotpotqa", "2wikimqa", "musique", "popqa"]
METRICS = [("f1", 100, "F1"), ("recall", 100, "Recall"), ("n_searches", 1, "Searches"),
           ("total_tokens", 1, "Tokens"), ("latency", 1, "Latency s")]


def load(split, ds, name):
    f = RESULTS_DIR / split / ds / f"{name}.jsonl"
    if not f.exists():
        return {}
    return {r["qid"]: r for r in map(json.loads, filter(str.strip, open(f)))}


def paired(a, b, n=5000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--base", default="ircot")
    ap.add_argument("--others", nargs="+", required=True)
    a = ap.parse_args()
    res, lines = [], ["| Dataset | Method | n | " + " | ".join(f"Δ {lab}" for _, _, lab in METRICS) + " |",
                      "|---|---|---:|" + "---:|" * len(METRICS)]
    for ds in DS:
        base = load(a.split, ds, a.base)
        for o in a.others:
            oth = load(a.split, ds, o)
            q = sorted(set(base) & set(oth))
            if not q:
                continue
            row = {"dataset": ds, "method": o, "n": len(q)}
            cells = []
            for k, sc, lab in METRICS:
                pairs = [(base[i].get(k), oth[i].get(k)) for i in q]
                pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                if not pairs:
                    cells.append("–")
                    continue
                m, lo, hi = paired([p[0] * sc for p in pairs], [p[1] * sc for p in pairs])
                row[k] = (m, lo, hi)
                star = "*" if lo > 0 or hi < 0 else ""
                fmt = "{:+.1f} [{:+.1f}, {:+.1f}]{}" if k != "total_tokens" else "{:+.0f} [{:+.0f}, {:+.0f}]{}"
                cells.append(fmt.format(m, lo, hi, star))
            res.append(row)
            lines.append(f"| {ds} | {o} | {len(q)} | " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n\n`*` = 95% paired-bootstrap CI excludes 0. Δ = method − " + a.base + ".\n"
    out = RESULTS_DIR / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"paired_{a.split}_vs_{a.base}.md").write_text(md)
    (out / f"paired_{a.split}_vs_{a.base}.json").write_text(json.dumps(res, indent=1))
    print(md)


if __name__ == "__main__":
    main()
