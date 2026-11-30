"""Vector-database layer.

The point of GateRAG is that the retrieval system is *not* a black box: every
search returns its raw similarity scores so the gate can read them.

  Embedder   - bge-small-en-v1.5 (normalised, cosine == inner product)
  FaissIndex - Flat (exact) | HNSW | IVF-PQ, all inner-product
  BM25Index  - bm25s lexical index (IRCoT's original retriever)
  Retriever  - dense | bm25 | hybrid (reciprocal-rank fusion), with search
               counting + timing, and a cache of passage embeddings that the
               gate uses for its (search-free) coverage signal.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import faiss
import numpy as np

from .config import INDEX_DIR
from .data import load_corpus

_EMBEDDER = {}


def get_embedder(name: str):
    if name not in _EMBEDDER:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = SentenceTransformer(name, device=device)
        model.max_seq_length = 256      # passages are ~100 words; caps memory
        _EMBEDDER[name] = model
    return _EMBEDDER[name]


class Embedder:
    def __init__(self, cfg):
        self.model = get_embedder(cfg["embed_model"])
        self.instr = cfg["query_instruction"]

    def passages(self, texts, batch_size=32):
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 1000, convert_to_numpy=True).astype("float32")

    def query(self, text):
        return self.model.encode([self.instr + text], normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")


def passage_string(p):
    return f"{p['title']}. {p['text']}"


# ---------------------------------------------------------------- FAISS
def build_faiss(emb: np.ndarray, cfg) -> faiss.Index:
    d = emb.shape[1]
    kind = cfg["index_type"]
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, cfg["hnsw_m"], faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
    elif kind == "ivfpq":
        nlist = min(cfg["ivf_nlist"], max(1, emb.shape[0] // 39))
        quant = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(quant, d, nlist, cfg["pq_m"], cfg["pq_nbits"], faiss.METRIC_INNER_PRODUCT)
        index.train(emb)
    else:
        raise ValueError(kind)
    index.add(emb)
    return index


def set_search_params(index, cfg):
    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = cfg["hnsw_ef_search"]
    elif isinstance(index, faiss.IndexIVFPQ):
        index.nprobe = cfg["ivf_nprobe"]


# ----------------------------------------------------------------- BM25
class BM25Index:
    def __init__(self, texts=None, path=None):
        import bm25s
        if path is not None:
            self.model = bm25s.BM25.load(str(path))
        else:
            self.model = bm25s.BM25()
            self.model.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)

    def save(self, path):
        self.model.save(str(path))

    def search(self, query, k):
        import bm25s
        toks = bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not toks.ids or not toks.ids[0]:
            return np.zeros(0, dtype="float32"), np.zeros(0, dtype="int64")
        ids, scores = self.model.retrieve(toks, k=k, show_progress=False)
        return scores[0].astype("float32"), ids[0].astype("int64")


# ------------------------------------------------------------ build/load
def index_paths(ds, cfg):
    base = INDEX_DIR / ds
    return {
        "emb": base / f"emb_{cfg['embed_model'].split('/')[-1]}.npy",
        "faiss": base / f"{cfg['index_type']}_{cfg['embed_model'].split('/')[-1]}.faiss",
        "bm25": base / "bm25",
        "meta": base / "meta.json",
    }


def build_indexes(ds, cfg, force=False):
    corpus = load_corpus(ds)
    paths = index_paths(ds, cfg)
    paths["emb"].parent.mkdir(parents=True, exist_ok=True)
    if force or not paths["emb"].exists():
        t = time.time()
        emb = Embedder(cfg).passages([passage_string(p) for p in corpus])
        np.save(paths["emb"], emb)
        print(f"[index] {ds}: embedded {len(corpus)} passages in {time.time() - t:.1f}s")
    emb = np.load(paths["emb"])
    if force or not paths["faiss"].exists():
        t = time.time()
        index = build_faiss(emb, cfg)
        faiss.write_index(index, str(paths["faiss"]))
        print(f"[index] {ds}: built {cfg['index_type']} index in {time.time() - t:.1f}s")
    if force or not paths["bm25"].exists():
        BM25Index([passage_string(p) for p in corpus]).save(paths["bm25"])
        print(f"[index] {ds}: built BM25 index")
    paths["meta"].write_text(json.dumps({"n_passages": len(corpus), "dim": int(emb.shape[1])}))


@dataclass
class Hit:
    pid: int
    title: str
    text: str
    score: float          # score used for ranking (cosine for dense, BM25, or RRF)
    dense_score: float    # cosine similarity (nan if unavailable) -- gate signal


class Retriever:
    """One object per (dataset, config). Counts searches and their latency."""

    def __init__(self, ds, cfg):
        self.cfg = cfg
        self.corpus = load_corpus(ds)
        paths = index_paths(ds, cfg)
        if not paths["faiss"].exists():
            build_indexes(ds, cfg)
        self.emb = np.load(paths["emb"])
        self.mode = cfg["retriever"]
        self.index = faiss.read_index(str(paths["faiss"]))
        set_search_params(self.index, cfg)
        self.bm25 = BM25Index(path=paths["bm25"]) if self.mode in ("bm25", "hybrid") else None
        self.embedder = Embedder(cfg)
        self.n_searches = 0
        self.search_time = 0.0

    def reset_counters(self):
        self.n_searches, self.search_time = 0, 0.0

    # embedding a query is not a database search; the gate may use it for free
    def embed_query(self, text):
        return self.embedder.query(text)[0]

    def _dense(self, qv, k):
        s, i = self.index.search(qv[None, :], k)
        keep = i[0] >= 0
        return s[0][keep], i[0][keep]

    def search(self, query: str, k: int, qv=None) -> list[Hit]:
        t = time.time()
        self.n_searches += 1
        if self.mode == "dense":
            qv = self.embed_query(query) if qv is None else qv
            scores, ids = self._dense(qv, k)
            hits = [self._hit(int(i), float(s), float(s)) for s, i in zip(scores, ids)]
        elif self.mode == "bm25":
            scores, ids = self.bm25.search(query, k)
            hits = [self._hit(int(i), float(s), self._cos(query, int(i), qv)) for s, i in zip(scores, ids)]
        else:  # hybrid: reciprocal-rank fusion of dense and BM25 top-(3k)
            qv = self.embed_query(query) if qv is None else qv
            ds_, di = self._dense(qv, 3 * k)
            bs, bi = self.bm25.search(query, 3 * k)
            rrf = {}
            for rank, i in enumerate(di):
                rrf[int(i)] = rrf.get(int(i), 0) + 1 / (60 + rank)
            for rank, i in enumerate(bi):
                rrf[int(i)] = rrf.get(int(i), 0) + 1 / (60 + rank)
            top = sorted(rrf.items(), key=lambda x: -x[1])[:k]
            hits = [self._hit(i, s, float(self.emb[i] @ qv)) for i, s in top]
        self.search_time += time.time() - t
        return hits

    def _cos(self, query, pid, qv):
        qv = self.embed_query(query) if qv is None else qv
        return float(self.emb[pid] @ qv)

    def _hit(self, pid, score, dense):
        p = self.corpus[pid]
        return Hit(pid, p["title"], p["text"], score, dense)
