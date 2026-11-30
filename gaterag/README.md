# GateRAG — Database-Aware Gating of Retrieval in Multi-Step RAG

CS 594 Vector Databases · research project (proposal: `Graph_Rag.pptx`)

**Final report (Phases 1–2):** [docs/GateRAG_Final_Report.pdf](docs/GateRAG_Final_Report.pdf)

**Research question.** Can signals from the retrieval system itself (top-1 similarity, the top-1/top-2
score gap, a new-entity check) replace Self-RAG's learned reflection tokens for deciding *when* to
retrieve in IRCoT-style multi-step RAG? The aim is to keep accuracy while cutting searches, latency and tokens.

| Phase | Scope | Status | Report |
|---|---|---|---|
| 1 | Baselines: NoR, OneR, IRCoT, FLARE-style, Self-RAG 7B on 4 datasets, with cost metrics | done | [docs/PHASE1.md](docs/PHASE1.md) |
| 2 | Gate v1: threshold rules on index signals, calibrated on dev, evaluated on test, with entity-check ablation | done | [docs/PHASE2.md](docs/PHASE2.md) |
| 3 | Gate v2 (classifier on logged signals) + index co-design (Flat/HNSW/IVF-PQ, top-k, hybrid) | next | — |
| 4 | Evaluation and write-up | — | — |

## Headline results (test, 100 questions × 4 datasets)

| | mean F1 | gold recall | searches/q | tokens/q | latency/q |
|---|---:|---:|---:|---:|---:|
| IRCoT | 35.4 | 87.3 | 4.01 | 8,659 | 8.1 s |
| **GateRAG v1** (title entity check, t25) | **38.2** | 86.3 | **3.09 (−23%)** | 7,953 | 7.3 s |
| GateRAG v1 (slide-12 text check, x50) | 36.6 | 82.5 | 2.25 (−44%) | 6,976 | 6.5 s |
| FLARE-style | 37.6 | 80.0 | 2.21 | 7,687 | 6.6 s |
| OneR | 36.1 | 80.7 | 1.00 | 2,615 | 6.2 s |

Gate v1 (title) cuts 18–30% of searches on every dataset without a significant F1 loss on any of them.
The slide-12 text check saves more searches but loses significant multi-hop recall. Details: [docs/PHASE2.md](docs/PHASE2.md).

## Layout

```
gaterag/
  config.py    every knob in one place (override with --set key=value)
  data.py      download + sample questions, build per-dataset corpora
  index.py     vector DB layer: FAISS Flat/HNSW/IVF-PQ, BM25, hybrid (RRF); returns raw scores
  llm.py       Ollama client; counts calls, prompt/completion tokens, latency; logprobs
  prompts.py   one shared CoT prompt + reader for every method; answer parsing
  methods.py   NoR, OneR, IRCoT, FLARE, SelfRAG, GateRAG
  gate.py      gate signals + Gate v1 rules
  metrics.py   EM, F1, Acc (Self-RAG "match"), gold-paragraph recall
scripts/
  prepare_data.py  build_index.py  run.py  summarize.py  tune_gate.py  compare.py  make_figures.py
  run_phase1.sh    run_phase2.sh
tests/test_core.py   unit tests (no LLM needed)
results/<split>/<dataset>/<method>[__tag].jsonl   one record per question, full trace
results/summary_<split>.{md,csv}, results/figures/*.png, results/phase2/*
```

## Reproduce

```bash
# 1. environment (macOS / Apple Silicon tested; 16 GB RAM is enough)
uv venv --python 3.11 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
# 2. local models (Ollama >= 0.12 for logprobs)
ollama pull llama3.2                                         # generator for all methods except Self-RAG
ollama pull hf.co/QuantFactory/selfrag_llama2_7b-GGUF:Q4_K_M # released Self-RAG 7B (4-bit)
# 3. data + indexes (~5 min)
python scripts/prepare_data.py
python scripts/build_index.py
# 4. experiments (resumable; ~6 h + ~4 h on an M4 MacBook)
./scripts/run_phase1.sh   # N=20 ./scripts/run_phase1.sh for a quick pass
./scripts/run_phase2.sh
python scripts/summarize.py --split test
python scripts/make_figures.py                               # report figures -> results/figures/report_*.png
python scripts/compare.py --split test --others gaterag__t25 gaterag__x50   # paired bootstrap vs IRCoT
python -m pytest tests -q
```

A single run: `python scripts/run.py --dataset hotpotqa --method gaterag --split test --n 20 --set gate_tau_sim=0.75 gate_entity=title --tag mytest`

## Setup at a glance

| | |
|---|---|
| Generator | Llama 3.2 3B Instruct (Q4, Ollama), temperature 0 |
| Self-RAG | released `selfrag_llama2_7b`, 4-bit GGUF |
| Embeddings / vector DB | bge-small-en-v1.5 (384-d, cosine) in FAISS `IndexFlatIP` (HNSW / IVF-PQ ready for Phase 3) |
| Datasets | HotpotQA, 2WikiMultihopQA, MuSiQue-Ans (dev sets), PopQA long-tail (s_pop < 100) |
| Corpora | multi-hop: all paragraphs of 1,000 sampled questions (6–12k passages); PopQA: Wikipedia lead sections of 495 subjects |
| Splits | 30 dev questions/dataset (tuning only), 100 test questions/dataset (reported) |
| IRCoT settings | K = 4 per search, ≤ 8 steps, ≤ 15 paragraphs, stop on "answer is" |
