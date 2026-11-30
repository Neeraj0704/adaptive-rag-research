"""Central configuration for GateRAG experiments.

Everything that changes results lives here, so a run is fully described by
(dataset, method, CONFIG overrides). Override from the CLI with --set key=value.
"""
from __future__ import annotations

import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "indexes"
RESULTS_DIR = ROOT / "results"

DATASETS = ["hotpotqa", "2wikimqa", "musique", "popqa"]
MULTIHOP = {"hotpotqa", "2wikimqa", "musique"}

DEFAULTS = {
    # ---- data ----
    "seed": 42,
    "pool_size": 1000,        # questions whose paragraphs form the corpus (multi-hop)
    "popqa_pool_size": 500,   # PopQA subjects whose Wikipedia pages form the corpus
    "n_dev": 30,              # dev questions (gate tuning only)
    "n_test": 100,            # test questions (reported numbers)

    # ---- vector database ----
    "embed_model": "BAAI/bge-small-en-v1.5",
    "query_instruction": "Represent this sentence for searching relevant passages: ",
    "index_type": "flat",     # flat | hnsw | ivfpq   (Phase 3 co-design study)
    "retriever": "dense",     # dense | bm25 | hybrid
    "hnsw_m": 32, "hnsw_ef_search": 64,
    "ivf_nlist": 256, "ivf_nprobe": 16, "pq_m": 48, "pq_nbits": 8,
    "chunk_words": 120,       # PopQA chunking (multi-hop corpora are already paragraph-level)

    # ---- generator ----
    "llm_model": "llama3.2",
    "llm_host": "http://localhost:11434",
    "num_ctx": 8192,
    "temperature": 0.0,
    "selfrag_model": "hf.co/QuantFactory/selfrag_llama2_7b-GGUF:Q4_K_M",

    # ---- retrieval budgets (IRCoT settings, slide 7) ----
    "k": 4,                   # paragraphs per search,  K in {2,4,6,8}
    "max_steps": 8,           # max reasoning steps
    "max_paragraphs": 15,     # total paragraph budget
    "oner_k": 15,             # OneR retrieves the full budget at once
    "max_sentence_tokens": 64,
    "reader_max_tokens": 200,

    # ---- FLARE-style adaptive baseline ----
    "flare_theta": 0.4,       # retrieve if any token prob in the look-ahead sentence < theta
    "flare_mask_beta": 0.4,   # mask tokens with prob < beta when forming the query

    # ---- Self-RAG (slide 4) ----
    "selfrag_threshold": 0.2,
    "selfrag_ndocs": 5,
    "selfrag_w_rel": 1.0, "selfrag_w_sup": 1.0, "selfrag_w_use": 0.5,
    "selfrag_max_tokens": 100,

    # ---- Gate v1 (Phase 2, slide 12) ----
    "gate_tau_sim": 0.80,     # skip only if top-1 score of last search >= tau_sim
    "gate_tau_gap": 0.02,     # ... and top1 - top2 >= tau_gap
    "gate_entity": "title",   # text (slide-12 wording) | title (refinement) | off
}


def get_config(overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in (overrides or {}).items():
        if k not in cfg:
            raise KeyError(f"unknown config key: {k}")
        default = DEFAULTS[k]
        if isinstance(v, str) and not isinstance(default, str):
            v = type(default)(v) if not isinstance(default, bool) else v.lower() in ("1", "true", "yes")
        cfg[k] = v
    return cfg


def parse_overrides(pairs: list[str] | None) -> dict:
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        out[k.strip()] = v.strip()
    return out
