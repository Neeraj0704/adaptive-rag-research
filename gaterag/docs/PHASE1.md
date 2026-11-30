# Phase 1 — Baselines

**Goal (slide 14):** build every baseline from slide 13 on all four datasets, measured with the quality
metrics (gold-paragraph recall, F1, EM) *and* the cost metrics the original papers do not report
(searches, LLM calls, tokens, latency per question).

## 1. Experimental setup

### Data
| Dataset | Source | Question pool | Corpus (passages / unique titles) | dev / test |
|---|---|---|---|---|
| HotpotQA | `hotpotqa/hotpot_qa` distractor, validation | 1,000 sampled (seed 42) | 9,736 / 9,735 | 30 / 100 |
| 2WikiMultihopQA | `framolfese/2WikiMultihopQA`, validation | 1,000 | 6,124 / 6,093 | 30 / 100 |
| MuSiQue-Ans | `dgslibisey/MuSiQue`, dev | 1,000 | 11,543 / 9,690 | 30 / 100 |
| PopQA (long-tail) | `akariasai/PopQA`, `s_pop < 100` as in Self-RAG | 500 | 575 / 489 | 30 / 100 |

**Corpus construction.** IRCoT retrieves from a full Wikipedia dump per dataset (millions of passages),
which is out of reach on a laptop. For the multi-hop datasets the corpus is the *union* of the context
paragraphs (gold + distractors) of 1,000 sampled questions. Every test question therefore competes with the
gold and distractor paragraphs of 999 other questions. That is much harder than the 10-paragraph
"distractor" setting, though still easier than open Wikipedia. For PopQA, Self-RAG's Contriever top-k
passages come from a separate Google Drive dump, so we built the corpus from the Wikipedia **lead sections** of the
495 sampled subjects (public Wikipedia API, batched; 98/100 test subjects have a page, and for 85/100 the
gold answer string literally appears in it, which is the effective ceiling for retrieval-based answers).

**Gold paragraphs** (for recall): HotpotQA/2Wiki `supporting_facts` titles, MuSiQue `is_supporting`
paragraph titles, PopQA the subject's page (`s_wiki_title`). Recall = fraction of gold titles among the
first 15 collected paragraphs (IRCoT's 15-paragraph budget).

### Vector database
`BAAI/bge-small-en-v1.5` embeddings (384-d, L2-normalised, so inner product = cosine), FAISS `IndexFlatIP`
(exact search) as the reference index. `gaterag/index.py` also implements HNSW, IVF-PQ, BM25 (bm25s) and
hybrid reciprocal-rank fusion; those are for the Phase 3 co-design study. Every search returns its raw
cosine scores, which is what the Phase 2 gate reads.

### Generator and prompts
All methods except Self-RAG use the same local generator, **Llama 3.2 3B Instruct** (Q4_K_M via Ollama,
temperature 0, 8k context). They also share **one prompt**: a system instruction, three hand-written
demonstrations (bridge, comparison, bridge; facts chosen not to overlap any evaluation question), the
retrieved paragraphs (`Wikipedia Title: …`), and the question. The model writes `Reasoning: <one fact per
sentence> … So the answer is: <span>.` Because prompts are identical, differences between methods
come from the **retrieval policy** alone.

We prefill the assistant turn with the CoT written so far (raw mode + explicit Llama-3 chat template), so
IRCoT/FLARE can generate exactly one next sentence at a time.

## 2. Methods (as implemented in `gaterag/methods.py`)

| Method | When it retrieves | What it retrieves with | Answer |
|---|---|---|---|
| **NoR** | never | — | CoT reader, no paragraphs |
| **OneR** | once | the question, K = 15 | CoT reader over the 15 paragraphs |
| **IRCoT** (Trivedi et al.) | question first (K = 4), then **after every CoT sentence** | the last CoT sentence, K = 4 new | separate CoT reader over all collected paragraphs |
| **FLARE-style** (Jiang et al. 2023) | question first; then only if the draft next sentence has a token with p < θ = 0.4 | the draft sentence with low-confidence tokens (p < 0.4) masked; the sentence is then regenerated | the CoT's own final answer (reader as fallback) |
| **Self-RAG 7B** (Asai et al.) | when the model asks for it (see below) | the question, top-5 | best of 5 parallel candidates by `exp(mean logprob) + 1.0·IsRel + 1.0·IsSup + 0.5·IsUse` |

IRCoT stops on "answer is" or after 8 steps. Paragraphs are de-duplicated and capped at 15. Once the cap
is hit, reasoning continues without retrieval, as in the paper. At every IRCoT step we also compute and **log**
the Phase 2 gate signals and whether the search found a new gold paragraph ("useful"). Those signals never
affect IRCoT's decisions; they are the calibration data for Gate v1 and the training data for Gate v2.

### Deviations from the papers (and why)
1. **Model size.** IRCoT used GPT-3 (175B) and Flan-T5; we use a 3B instruct model running locally, so absolute
   scores are lower. The comparison that matters for this project is *between policies at a fixed generator*.
2. **Corpus.** Pooled dataset paragraphs instead of full Wikipedia (see above). Recall is therefore higher for
   every method than in the IRCoT paper, and the gap between one-step and multi-step retrieval is smaller.
3. **Dense retriever instead of BM25.** IRCoT used BM25. We use a dense vector index because the project is about
   vector-DB signals. BM25 and hybrid retrieval are implemented and are part of the Phase 3 study.
4. **Self-RAG retrieval decision.** The paper retrieves when `p([Retrieval]) / (p([Retrieval]) + p([No Retrieval]))
   > 0.2` at the first output position, computed over the full vocabulary. Ollama exposes only the top-20
   logprobs, and with the 4-bit model neither token is in the top 20 at that position. We therefore use the
   segment-level signal the model was also trained to emit: retrieve if the no-retrieval generation contains
   `[Retrieval]`, or if the 0.2 ratio is exceeded at any position where both tokens are visible. The rest
   (5 passages in parallel, critique-token scoring with weights 1.0/1.0/0.5) follows the paper.
5. **Self-RAG outputs sentences, not spans.** EM/F1 penalise this, so we also report **Acc** (gold answer
   string contained in the output), which is Self-RAG's own PopQA metric.
6. **FLARE** originally generates long-form text; we use its active-retrieval rule inside the same CoT format.

## 3. Results (100 test questions per dataset, 2,000 runs in total)

Full tables with EM, Acc and LLM calls: [`results/summary_test.md`](../results/summary_test.md).
F1 intervals are 95% bootstrap CIs. Recall = gold paragraphs found within the 15-paragraph budget.

| Dataset | Method | F1 (95% CI) | Acc | Recall | Searches/q | Tokens/q | Latency/q |
|---|---|---:|---:|---:|---:|---:|---:|
| **HotpotQA** | NoR | 21.1 (13.8–28.0) | 14 | – | 0 | 597 | 1.2 s |
| | OneR | **50.3** (41.4–58.8) | 40 | 88.5 | 1.00 | 2,667 | 6.4 s |
| | IRCoT | 45.2 (35.8–53.4) | 35 | **89.5** | 4.00 | 8,531 | 7.9 s |
| | FLARE-style | 39.5 (30.6–48.1) | 30 | 80.5 | 2.24 | 7,540 | 6.5 s |
| | Self-RAG 7B | 25.3 (19.3–31.3) | 33 | 75.0 | 0.96 | 1,084 | 11.1 s |
| **2WikiMQA** | NoR | 17.6 (10.9–25.8) | 16 | – | 0 | 605 | 1.5 s |
| | OneR | 16.4 (9.8–23.4) | 13 | 72.2 | 1.00 | 3,382 | 8.3 s |
| | IRCoT | 20.7 (13.1–28.4) | 19 | **87.8** | 3.90 | 9,933 | 9.2 s |
| | FLARE-style | **27.2** (19.3–35.1) | 23 | 76.8 | 1.62 | 7,083 | 6.2 s |
| | Self-RAG 7B | 18.2 (13.2–23.5) | **36** | 68.0 | 1.00 | 1,438 | 13.3 s |
| **MuSiQue** | NoR | 5.7 (2.1–9.7) | 3 | – | 0 | 607 | 1.4 s |
| | OneR | 14.7 (8.5–21.7) | 12 | 64.0 | 1.00 | 2,602 | 6.3 s |
| | IRCoT | **20.0** (13.1–27.8) | **16** | **73.8** | 4.61 | 10,595 | 10.0 s |
| | FLARE-style | 15.2 (9.0–21.8) | 10 | 64.6 | 2.97 | 11,283 | 9.6 s |
| | Self-RAG 7B | 10.3 (6.3–14.7) | 13 | 56.1 | 0.98 | 1,148 | 12.8 s |
| **PopQA** | NoR | 20.1 (12.5–28.0) | 18 | – | 0 | 574 | 0.9 s |
| | OneR | 63.0 (54.3–71.3) | 61 | 98.0 | 1.00 | 1,808 | 3.7 s |
| | IRCoT | 55.6 (46.5–64.6) | 54 | 98.0 | 3.51 | 5,577 | 5.1 s |
| | FLARE-style | **68.4** (59.0–77.4) | 66 | 98.0 | 2.00 | 4,843 | 4.1 s |
| | Self-RAG 7B | 29.6 (26.0–33.5) | **76** | 98.0 | 1.00 | 738 | 8.2 s |

![F1 vs searches](../results/figures/f1_vs_searches_test.png)

**Paired differences** (same 100 questions, 5,000-sample paired bootstrap, 95% CI):

| Dataset | IRCoT − OneR, F1 | IRCoT − OneR, Recall | FLARE − IRCoT, F1 |
|---|---:|---:|---:|
| HotpotQA | −5.1 [−13.5, 3.0] | +1.0 [−3.0, 5.0] | −5.6 [−13.8, 2.6] |
| 2WikiMQA | +4.4 [−3.9, 12.7] | **+15.5 [10.8, 20.5]** | +6.5 [−1.9, 15.0] |
| MuSiQue | +5.3 [−3.7, 14.1] | **+9.8 [4.7, 15.3]** | −4.9 [−13.4, 3.1] |
| PopQA | −7.4 [−16.8, 1.9] | 0.0 | **+12.8 [4.5, 21.2]** |

## 4. Findings

1. **IRCoT's retrieval gain reproduces where the paper says it should.** On the two compositional multi-hop
   sets, interleaving reasoning with search finds significantly more gold paragraphs than one-step retrieval:
   +15.5 recall on 2WikiMQA and +9.8 on MuSiQue. The paper (GPT-3, BM25, full Wikipedia) reports +22.6 and +12.5.
   On HotpotQA our pooled corpus is easy enough that one search already finds 88.5% of gold paragraphs, so IRCoT
   has nothing left to find (+1.0).
2. **The recall gain mostly does not reach answer F1 with a 3B model.** All IRCoT−OneR F1 differences have
   CIs that cross zero. The small generator, not retrieval, is the bottleneck on multi-hop answers (e.g. MuSiQue:
   73.8% recall but 20.0 F1).
3. **IRCoT pays 3.5–4.6 searches, 3–4× the tokens and 1.2–1.6× the latency per question for that.** On the
   single-hop PopQA every extra search is pure cost: same recall as OneR (98%), 3.1× the tokens, and 7.4 F1
   *lower* (not significant). Extra retrieved paragraphs distract the small model.
4. **Deciding *when* to retrieve already pays off.** FLARE-style confidence gating uses 35–57% fewer searches than
   IRCoT. It is the best method on 2WikiMQA and PopQA (PopQA: +12.8 F1 over IRCoT, significant). But it
   loses 9–11 recall points on every multi-hop set, because a confident model skips hops it should have searched
   for. It also needs token log-probabilities, which many hosted APIs do not expose, and it spends extra LLM calls
   regenerating sentences (tokens/q similar to IRCoT).
5. **Self-RAG 7B (4-bit) almost always retrieves (96–100%) and answers in sentences.** That is why its EM/F1 are
   low but its Acc is the best on PopQA (76) and 2WikiMQA (36). For comparison, the paper reports PopQA Acc 54.9
   for Self-RAG 7B; our small PopQA corpus makes retrieval easier. It is the cheapest in tokens (single
   retrieval, no CoT) but the slowest in latency (6 LLM calls per question: 1 decision + 5 parallel candidates,
   run sequentially here).

**What this means for Phase 2.** Recall gains from multi-step retrieval are real but concentrated in a few
of IRCoT's searches. In the IRCoT dev traces, **only 14% of follow-up searches found a new gold paragraph**
(PopQA 3%, HotpotQA 7%, 2Wiki 14%, MuSiQue 29%; see [PHASE2.md](PHASE2.md)). A gate that skips the other 86%
while keeping the hop-finding ones should approach IRCoT's recall at a fraction of its cost. That is the hypothesis
on slide 11.

## 5. Caveats
* 100 questions per dataset gives ±8 F1 confidence intervals. Differences under ~8 F1 points should be read as
  trends unless the paired CI excludes zero.
* Ollama on Apple Silicon is not bit-deterministic even at temperature 0 (prefix-cache reuse). Re-running a
  method changes a few answers; the smoke tests showed identical policies differing by a few F1 points on 10 questions.
* Latency is wall-clock on one M4 MacBook (16 GB) with one request at a time. It is comparable across methods,
  not across machines.
