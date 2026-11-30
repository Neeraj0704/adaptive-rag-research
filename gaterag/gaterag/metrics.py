"""Quality metrics (slide 13): EM, F1 (SQuAD normalisation), Acc (Self-RAG's
"match": a gold answer string appears in the prediction), and recall of gold
paragraphs within the 15-paragraph budget. Cost metrics are logged per question
by the methods themselves (searches, LLM calls, tokens, latency)."""
from __future__ import annotations

import re
import string
from collections import Counter


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: list[str]) -> float:
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def f1(pred: str, golds: list[str]) -> float:
    best = 0.0
    pt = normalize(pred).split()
    for g in golds:
        gt = normalize(g).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if same == 0:
            continue
        prec, rec = same / len(pt), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def acc(pred: str, golds: list[str]) -> float:
    p = normalize(pred)
    return float(any(normalize(g) and normalize(g) in p for g in golds))


def _title_norm(t: str) -> str:
    return normalize(t)


def gold_recall(retrieved_titles: list[str], gold_titles: list[str], budget: int = 15) -> float | None:
    if not gold_titles:
        return None
    got = {_title_norm(t) for t in retrieved_titles[:budget]}
    return sum(_title_norm(g) in got for g in gold_titles) / len(gold_titles)


def score(record: dict, gold: dict, budget: int = 15) -> dict:
    pred = record["prediction"]
    return {
        "em": exact_match(pred, gold["answers"]),
        "f1": f1(pred, gold["answers"]),
        "acc": acc(pred, gold["answers"]),
        "recall": gold_recall(record.get("retrieved_titles", []), gold["gold_titles"], budget),
    }
