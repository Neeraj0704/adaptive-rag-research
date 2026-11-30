"""Run one method on one dataset split. Resumable: already-answered qids are skipped.

Usage:
  python scripts/run.py --dataset hotpotqa --method ircot --split test --n 100
  python scripts/run.py --dataset hotpotqa --method gaterag --split dev --set gate_tau_sim=0.85 --tag s85
Output: results/<split>/<dataset>/<method>[__<tag>].jsonl  (+ a .config.json next to it)
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaterag.config import RESULTS_DIR, get_config, parse_overrides
from gaterag.data import load_questions
from gaterag.index import Retriever
from gaterag.methods import METHODS
from gaterag.metrics import score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=None, help="limit number of questions")
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()

    overrides = parse_overrides(a.set)
    cfg = get_config(overrides)
    qs = load_questions(a.dataset, a.split)[: a.n]
    out = RESULTS_DIR / a.split / a.dataset / (a.method + (f"__{a.tag}" if a.tag else "") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".config.json").write_text(json.dumps({"overrides": overrides, "config": cfg}, indent=1))
    done = set()
    if out.exists():
        done = {json.loads(l)["qid"] for l in open(out) if l.strip()}
    todo = [q for q in qs if q["qid"] not in done]
    print(f"[run] {a.dataset}/{a.method}{'/' + a.tag if a.tag else ''} {a.split}: "
          f"{len(done)} done, {len(todo)} to go -> {out}", flush=True)
    if not todo:
        return
    method = METHODS[a.method](cfg, Retriever(a.dataset, cfg))
    t0 = time.time()
    with open(out, "a") as f:
        for i, q in enumerate(todo):
            rec = method.run(q) if a.method in ("nor", "oner") else method.run(q, gold_titles=q["gold_titles"])
            rec.update(score(rec, q, cfg["max_paragraphs"]))
            rec["gold"] = q["answers"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  [{i + 1}/{len(todo)}] {el / (i + 1):.1f}s/q  pred={rec['prediction'][:40]!r} "
                      f"gold={q['answers'][0][:30]!r} f1={rec['f1']:.2f} searches={rec['n_searches']}", flush=True)


if __name__ == "__main__":
    main()
