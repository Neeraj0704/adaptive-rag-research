"""Dataset preparation: questions + per-dataset retrieval corpora.

Output per dataset (data/processed/<ds>/):
  questions.jsonl  {qid, question, answers[list], gold_titles[list], split(dev|test|pool), type}
  corpus.jsonl     {pid, title, text}

Corpus construction (documented in docs/PHASE1.md):
  * HotpotQA / 2WikiMQA / MuSiQue: union of the context paragraphs (gold + distractors)
    of `pool_size` sampled dev questions. Each question therefore competes with the
    distractors of ~1000 other questions, which is much harder than the 10-paragraph
    "distractor" setting while staying small enough to index on a laptop.
  * PopQA (long-tail subset, s_pop < 100, as in Self-RAG): Wikipedia lead sections of the
    subjects of `popqa_pool_size` sampled questions, fetched from the public
    Wikipedia API and chunked into ~120-word passages.
"""
from __future__ import annotations

import json
import random
import re
import time

import pandas as pd
import requests

from .config import DATA_PROC, DATA_RAW

RAW_URLS = {
    "hotpotqa": ("hotpotqa_dev.parquet",
                 "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet"),
    "2wikimqa": ("2wiki_dev.parquet",
                 "https://huggingface.co/datasets/framolfese/2WikiMultihopQA/resolve/main/data/validation-00000-of-00001.parquet"),
    "musique": ("musique_dev.jsonl",
                "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl"),
    "popqa": ("popqa_test.tsv",
              "https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv"),
}
WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "GateRAG-course-project/0.1 (academic research; python-requests)"


# --------------------------------------------------------------------------- io
def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def download_raw(ds: str):
    fname, url = RAW_URLS[ds]
    path = DATA_RAW / fname
    if not path.exists():
        DATA_RAW.mkdir(parents=True, exist_ok=True)
        print(f"[data] downloading {ds} -> {path}")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load_questions(ds: str, split: str | None = None):
    rows = read_jsonl(DATA_PROC / ds / "questions.jsonl")
    return [r for r in rows if split is None or r["split"] == split]


def load_corpus(ds: str):
    return read_jsonl(DATA_PROC / ds / "corpus.jsonl")


def _assign_splits(qs, n_dev, n_test):
    for i, q in enumerate(qs):
        q["split"] = "dev" if i < n_dev else ("test" if i < n_dev + n_test else "pool")
    return qs


# ------------------------------------------------------------------ multi-hop
def _prepare_hotpot_like(ds, cfg):
    path = download_raw(ds)
    df = pd.read_parquet(path)
    rng = random.Random(cfg["seed"])
    idx = list(range(len(df)))
    rng.shuffle(idx)
    idx = idx[: cfg["pool_size"]]

    qs, corpus, seen = [], [], {}
    for i in idx:
        r = df.iloc[i]
        ctx = r["context"]
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            text = " ".join(s.strip() for s in sents).strip()
            key = (title, text)
            if key not in seen:
                seen[key] = len(corpus)
                corpus.append({"pid": len(corpus), "title": str(title), "text": text})
        qs.append({
            "qid": str(r["id"]), "question": str(r["question"]), "answers": [str(r["answer"])],
            "gold_titles": sorted(set(map(str, r["supporting_facts"]["title"]))),
            "type": str(r["type"]),
        })
    return _assign_splits(qs, cfg["n_dev"], cfg["n_test"]), corpus


def _prepare_musique(cfg):
    path = download_raw("musique")
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r.get("answerable", True)]
    rng = random.Random(cfg["seed"])
    rng.shuffle(rows)
    rows = rows[: cfg["pool_size"]]

    qs, corpus, seen = [], [], {}
    for r in rows:
        for p in r["paragraphs"]:
            key = (p["title"], p["paragraph_text"])
            if key not in seen:
                seen[key] = len(corpus)
                corpus.append({"pid": len(corpus), "title": p["title"], "text": p["paragraph_text"]})
        gold = sorted({p["title"] for p in r["paragraphs"] if p.get("is_supporting")})
        qs.append({
            "qid": r["id"], "question": r["question"],
            "answers": [r["answer"]] + list(r.get("answer_aliases", [])),
            "gold_titles": gold, "type": r["id"].split("__")[0],
        })
    return _assign_splits(qs, cfg["n_dev"], cfg["n_test"]), corpus


# ---------------------------------------------------------------------- PopQA
def _fetch_wiki_intros(titles: list[str], session: requests.Session) -> dict | None:
    """Lead sections of up to 20 pages in ONE request (the Wikimedia API rate-limits
    unauthenticated clients hard, so we batch and honour Retry-After).
    Returns {requested_title: extract} or None if the request kept failing."""
    params = {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 20,
              "redirects": 1, "format": "json", "formatversion": 2, "titles": "|".join(titles)}
    for attempt in range(6):
        try:
            r = session.get(WIKI_API, params=params, timeout=60)
            if r.status_code == 429:
                wait = int(r.headers.get("retry-after", 30)) + 1
                print(f"[popqa] rate limited, waiting {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            q = r.json().get("query", {})
            alias = {}
            for m in q.get("normalized", []) + q.get("redirects", []):
                alias[m["from"]] = m["to"]
            by_title = {p["title"]: p.get("extract") or "" for p in q.get("pages", [])}
            out = {}
            for t in titles:
                cur = t
                for _ in range(3):
                    cur = alias.get(cur, cur)
                out[t] = by_title.get(cur, "")
            return out
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
    return None


def chunk_text(text: str, n_words: int):
    # drop section headings ("== History ==") and empty lines, then window by words
    text = re.sub(r"\n=+[^=\n]+=+\n", "\n", text)
    words = text.split()
    return [" ".join(words[i:i + n_words]) for i in range(0, len(words), n_words)]


def _prepare_popqa(cfg):
    path = download_raw("popqa")
    df = pd.read_csv(path, sep="\t")
    df = df[df["s_pop"] < 100].reset_index(drop=True)          # long-tail subset (Self-RAG)
    rng = random.Random(cfg["seed"])
    idx = list(range(len(df)))
    rng.shuffle(idx)
    df = df.iloc[idx[: cfg["popqa_pool_size"]]].reset_index(drop=True)

    cache_path = DATA_RAW / "popqa_wiki_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cache = {k: v for k, v in cache.items() if v}           # never trust cached failures
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    titles = sorted(set(df["s_wiki_title"].astype(str)))
    todo = [t for t in titles if t not in cache]
    for n in range(0, len(todo), 20):
        got = _fetch_wiki_intros(todo[n:n + 20], session)
        if got:
            cache.update({k: v for k, v in got.items() if v})
        print(f"[popqa] fetched {min(n + 20, len(todo))}/{len(todo)} wikipedia lead sections")
        cache_path.write_text(json.dumps(cache))
        time.sleep(1.0)

    corpus = []
    for t in titles:
        # keep the first ~2,400 words of each page (lead + early sections)
        for chunk in chunk_text(cache.get(t, ""), cfg["chunk_words"])[:20]:
            corpus.append({"pid": len(corpus), "title": t, "text": chunk})

    qs = []
    for _, r in df.iterrows():
        qs.append({
            "qid": str(r["id"]), "question": r["question"],
            "answers": json.loads(r["possible_answers"]),
            "gold_titles": [str(r["s_wiki_title"])], "type": r["prop"],
            "has_page": bool(cache.get(str(r["s_wiki_title"]))),
        })
    return _assign_splits(qs, cfg["n_dev"], cfg["n_test"]), corpus


def prepare(ds: str, cfg: dict):
    if ds in ("hotpotqa", "2wikimqa"):
        qs, corpus = _prepare_hotpot_like(ds, cfg)
    elif ds == "musique":
        qs, corpus = _prepare_musique(cfg)
    elif ds == "popqa":
        qs, corpus = _prepare_popqa(cfg)
    else:
        raise ValueError(ds)
    out = DATA_PROC / ds
    write_jsonl(out / "questions.jsonl", qs)
    write_jsonl(out / "corpus.jsonl", corpus)
    n = {s: sum(q["split"] == s for q in qs) for s in ("dev", "test", "pool")}
    print(f"[data] {ds}: {len(corpus)} passages, questions {n}")
    return qs, corpus
