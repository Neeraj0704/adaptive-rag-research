# Phase 2 — Gate v1: database-aware gating of retrieval

**Goal (slides 12–14):** put a gate in front of every follow-up search in IRCoT. The gate decides from signals the
vector database already produces, with no training. Then measure how much retrieval cost it removes and what that
does to accuracy, on the same 4 × 100 test questions as Phase 1.

**Short answer.** It works, with one important change from the slide-12 design.

- **Title variant.** With the new-entity check refined to ask "do I already have a passage *about* this entity?",
  Gate v1 (t25) removes **18–30% of searches** on every dataset (all significant) and cuts tokens and latency. Its F1 is
  never significantly worse than IRCoT's, and it is significantly better on PopQA.
- **Slide-12 wording.** The check as written on slide 12 ("does the entity appear anywhere in the collected text?")
  removes **~45% of searches**. But it loses significant gold-paragraph recall on all three multi-hop datasets and
  significant F1 on MuSiQue. It behaves almost exactly like having *no* entity check.
- **Selection.** The pre-registered dev protocol picked the slide-12 variant (x50). Those results are reported as the
  "selected" row, and the title variant is the one we recommend. Section 5 explains why both are shown.

## 1. What the gate does

IRCoT (Phase 1) searches after **every** reasoning sentence: an initial search on the question with K = 4, then
one search per generated sentence, until the answer is written or 15 paragraphs are collected. Gate v1 adds one
decision before each follow-up search:

```
after generating reasoning sentence s_t:
    signals  = top-1 score and top-1/top-2 gap of the most recent search,
               entities named in s_t, and which of them are "new"
    SKIP the search  iff   top1 >= tau_sim  AND  gap >= tau_gap  AND  no new entity in s_t
    otherwise        search the index with s_t (as in IRCoT)
```

Implementation: [`gaterag/gate.py`](../gaterag/gate.py) (`compute_signals`, `GateV1.decide`) and the
`GateRAG` class in [`gaterag/methods.py`](../gaterag/methods.py). Everything else is the same as IRCoT: prompt,
demonstrations, K, step limit, paragraph budget, reader. A skipped search therefore saves the retrieval and the
paragraphs it would have added to the prompt, and nothing else. In particular it does not save an LLM call, because
the next sentence is generated either way.

**Signals (all free at decision time).**

| Signal | Definition | Cost |
|---|---|---|
| `top1` | cosine score of the best hit of the last search (bge-small, FAISS inner product) | already computed |
| `gap` | top-1 − top-2 score of the last search | already computed |
| entities | capitalised spans (with "of", "the", "de" … connectors) and quoted strings in the sentence, minus a stop list | regex, µs |
| `new_ent_text` (**slide 12**) | entity string does not occur anywhere in the collected titles + texts | string match |
| `new_ent_title` (**refinement**) | no collected passage has that entity as (part of) its **title** | string match |
| `coverage` | max cosine of the sentence to any collected passage (logged only, for Gate v2) | 1 embedding + 1 matvec |

**Why a title variant.** We found the problem in the Phase 1 traces. In a bridge question the next entity is
almost always *mentioned* in a passage we already have, which is how the model learned of it. "Lost Gravity was
manufactured by **Mack Rides**" is written right after reading the Lost Gravity passage, which contains
"Mack Rides". The slide-12 check therefore says "nothing new" and lets the gate skip exactly the hop that
multi-hop QA needs. The title variant asks whether we have a passage **about** Mack Rides, and we don't, so it
searches. The unit test `test_title_vs_text_new_entity` in [tests/test_core.py](../tests/test_core.py) pins this
case down.

## 2. Do the signals carry information? (dev, before any gating)

The IRCoT dev runs (30 questions per dataset) log the signals at each of the 351 follow-up searches. They also log
whether the search was **useful**, meaning it added a gold-title paragraph not already collected. This oracle
label is logged for analysis and for Gate v2. It is never used by the gate.
(`python scripts/tune_gate.py analyze` → `results/phase2/signal_analysis.md`, figure
`results/figures/gate_signal_histograms.png`.)

| Dataset | follow-up searches | useful | AUC top1 | AUC gap | AUC coverage | P(useful \| new-ent **text**) / without | P(useful \| new-ent **title**) / without |
|---|---:|---:|---:|---:|---:|---:|---:|
| HotpotQA | 85 | 7% | 0.45 | 0.42 | 0.46 | 0.20 / 0.05 | 0.10 / 0.03 |
| 2WikiMQA | 90 | 14% | 0.28 | 0.47 | 0.84 | 0.09 / 0.15 | 0.30 / 0.00 |
| MuSiQue | 97 | 29% | 0.49 | 0.57 | 0.52 | 0.28 / 0.29 | 0.32 / 0.21 |
| PopQA | 79 | 3% | 0.10 | 0.14 | 0.46 | 0.00 / 0.03 | 0.02 / 0.07 |
| **All** | **351** | **14%** | **0.40** | **0.40** | **0.59** | **0.15 / 0.14** | **0.18 / 0.07** |

AUC = P(signal of a useful search > signal of a wasted one). For top1 and gap, the slide-12 premise predicts AUC < 0.5: if the
last search was confident, the next one is less likely to help.

1. **86% of IRCoT's follow-up searches add no gold paragraph.** That is the cost the gate attacks.
2. **top1 and gap point the way slide 12 assumed, but weakly** (AUC 0.40 overall). They are strong on PopQA (0.10)
   and 2Wiki (0.28), and carry nothing on HotpotQA and MuSiQue (~0.5).
3. **The slide-12 entity check carries no information** (15% vs 14%). **The title check does:** a search is 2.6×
   more likely to be useful when it fires (18% vs 7%), and on 2Wiki no search was useful when it did not fire
   (30% vs 0%).
4. `coverage` (not used by v1) is the best single signal on 2Wiki (AUC 0.84), a candidate feature for Gate v2.

## 3. Calibration protocol (dev only)

Raw cosine scores are not comparable across corpora. The default `tau_sim = 0.80` never fires on corpora whose
typical top-1 is ~0.70. So thresholds are set as **percentiles of each index's own top-1 / gap distribution**
at IRCoT's dev search steps (`tune_gate.py resolve`). "q50" means tau_sim = the median top-1 on that dataset's dev
traces:

| Dataset | tau_sim q25 | q50 | q75 |
|---|---:|---:|---:|
| HotpotQA | 0.722 | 0.792 | 0.845 |
| 2WikiMQA | 0.709 | 0.776 | 0.825 |
| MuSiQue | 0.712 | 0.759 | 0.806 |
| PopQA | 0.696 | 0.759 | 0.843 |

Six configurations were run on dev (30 q × 4 datasets each):

| Tag | tau_sim | tau_gap | entity check | dev mean F1 | dev searches/q |
|---|---|---|---|---:|---:|
| IRCoT (no gate) | – | – | – | 41.4 | 3.93 |
| t25 | q25 | 0 | title | 42.2 | 3.16 |
| t50 | q50 | 0 | title | 42.6 | 3.43 |
| t75 | q75 | 0 | title | 43.1 | 3.73 |
| t50g50 | q50 | q50 | title | 43.4 | 3.55 |
| **x50** | q50 | 0 | **text (slide 12)** | 40.5 | **2.54** |
| o50 | q50 | 0 | off | 38.2 | 2.12 |

**Selection rule (fixed before looking at test):** choose the configuration with the fewest searches whose mean dev
F1 over the four datasets is within 2 points of IRCoT's. That rule selects **x50** (40.5 vs 41.4 F1, −35% searches).
The gap threshold (t50g50) added searches without a meaningful F1 change, so `tau_gap = 0` everywhere else. The
gap signal is effectively absorbed by top1 at these settings.

The test set then ran: the selected point (x50); the same q50 threshold with the title check (t50) and with no
entity check (o50), as the entity-check ablation; and t25 and t75, to trace the trade-off curve. That is 5 × 4 × 100
= 2,000 test runs, executed sequentially after Phase 1 on the same machine, so latencies are comparable.

## 4. Test results (100 questions per dataset)

F1 / gold recall @15 / searches per question / tokens per question / latency per question (s).
Full tables with EM, Acc and CIs: `results/summary_test.md`.

| Method | HotpotQA | 2WikiMQA | MuSiQue | PopQA |
|---|---|---|---|---|
| OneR | 50.3 / 88.5 / 1.00 / 2,667 / 6.4 | 16.4 / 72.2 / 1.00 / 3,382 / 8.3 | 14.7 / 64.0 / 1.00 / 2,602 / 6.3 | 63.0 / 98 / 1.00 / 1,808 / 3.7 |
| FLARE-style | 39.5 / 80.5 / 2.24 / 7,540 / 6.5 | 27.2 / 76.8 / 1.62 / 7,083 / 6.2 | 15.2 / 64.6 / 2.97 / 11,283 / 9.6 | 68.4 / 98 / 2.00 / 4,843 / 4.1 |
| **IRCoT** | 45.2 / 89.5 / 4.00 / 8,531 / 7.9 | 20.7 / 87.8 / 3.90 / 9,933 / 9.2 | 20.0 / 73.8 / 4.61 / 10,595 / 10.0 | 55.6 / 98 / 3.51 / 5,577 / 5.1 |
| GateRAG **t25** (title) | **50.4** / 89.0 / 2.94 / 7,725 / 7.2 | 22.8 / 86.2 / 2.74 / 8,952 / 8.1 | 18.9 / 72.0 / 3.78 / 9,915 / 9.3 | 60.9 / 98 / 2.89 / 5,220 / 4.7 |
| GateRAG t50 (title) | 49.0 / 89.5 / 3.25 / 7,970 / 7.4 | 22.4 / 86.8 / 3.03 / 9,287 / 8.6 | 19.4 / 72.6 / 3.87 / 9,975 / 9.5 | 59.3 / 98 / 3.04 / 5,324 / 4.8 |
| GateRAG t75 (title) | 48.4 / 89.5 / 3.55 / 8,124 / 7.6 | 24.3 / 87.2 / 3.30 / 9,499 / 8.7 | 19.1 / 72.3 / 4.12 / 10,292 / 9.7 | 58.1 / 98 / 3.36 / 5,487 / 4.9 |
| GateRAG **x50** (text, *selected*) | 41.4 / 82.5 / 2.10 / 6,458 / 6.0 | 24.4 / 83.2 / 2.40 / 8,529 / 7.8 | 13.5 / 66.4 / 2.41 / 8,074 / 7.8 | 67.1 / 98 / 2.10 / 4,841 / 4.2 |
| GateRAG o50 (no entity) | 41.4 / 81.5 / 1.95 / 6,143 / 5.8 | 23.7 / 81.2 / 2.10 / 8,007 / 7.2 | 11.4 / 61.0 / 1.94 / 7,306 / 7.2 | 61.4 / 98 / 1.59 / 4,414 / 3.8 |

**Averaged over the four datasets:**

| Method | F1 | Recall | Searches/q | vs IRCoT | Tokens/q | Latency/q |
|---|---:|---:|---:|---:|---:|---:|
| IRCoT | 35.4 | 87.3 | 4.01 | – | 8,659 | 8.06 s |
| GateRAG t25 (title) | **38.2** | 86.3 | 3.09 | **−23%** | 7,953 (−8%) | 7.32 s (−9%) |
| GateRAG t50 (title) | 37.6 | 86.7 | 3.30 | −18% | 8,139 (−6%) | 7.56 s (−6%) |
| GateRAG t75 (title) | 37.5 | 86.8 | 3.58 | −11% | 8,351 (−4%) | 7.74 s (−4%) |
| GateRAG x50 (text, selected) | 36.6 | 82.5 | 2.25 | −44% | 6,976 (−19%) | 6.48 s (−20%) |
| GateRAG o50 (no entity) | 34.5 | 80.4 | 1.90 | −53% | 6,467 (−25%) | 6.00 s (−26%) |
| OneR | 36.1 | 80.7 | 1.00 | −75% | 2,615 | 6.19 s |
| FLARE-style | 37.6 | 80.0 | 2.21 | −45% | 7,687 | 6.57 s |

![F1 vs searches](../results/figures/f1_vs_searches_test.png)

(Also: `f1_vs_tokens_test.png` and `f1_vs_latency_test.png` in `results/figures/`.)

### Paired differences against IRCoT (same questions, 5,000-sample paired bootstrap, 95% CI; `*` = CI excludes 0)

Produced by `python scripts/compare.py --split test --others ...` → `results/phase2/paired_test_vs_ircot.md`.

| Dataset | Gate | Δ F1 | Δ Recall | Δ Searches | Δ Tokens | Δ Latency (s) |
|---|---|---:|---:|---:|---:|---:|
| HotpotQA | t25 | +5.2 [−0.9, +11.7] | −0.5 [−2.5, +1.0] | −1.1* | −807* | −0.8* |
| HotpotQA | t50 | +3.9 [−2.0, +10.0] | 0.0 [−1.5, +1.5] | −0.8* | −561* | −0.6* |
| HotpotQA | x50 | −3.7 [−12.4, +4.9] | **−7.0 [−11.0, −3.5]\*** | −1.9* | −2,073* | −1.9* |
| HotpotQA | o50 | −3.7 [−12.3, +4.8] | **−8.0 [−12.0, −4.5]\*** | −2.0* | −2,388* | −2.2* |
| 2WikiMQA | t25 | +2.0 [−3.4, +7.9] | −1.5 [−3.5, +0.2] | −1.2* | −981* | −1.0* |
| 2WikiMQA | t50 | +1.7 [−2.4, +6.1] | −1.0 [−2.8, +0.5] | −0.9* | −645* | −0.6* |
| 2WikiMQA | t75 | **+3.6 [+0.6, +7.4]\*** | −0.5 [−2.0, +0.8] | −0.6* | −433* | −0.5* |
| 2WikiMQA | x50 | +3.7 [−2.7, +10.0] | **−4.5 [−7.2, −2.2]\*** | −1.5* | −1,403* | −1.4* |
| 2WikiMQA | o50 | +2.9 [−4.1, +9.9] | **−6.5 [−9.8, −3.8]\*** | −1.8* | −1,926* | −2.0* |
| MuSiQue | t25 | −1.1 [−4.7, +1.8] | −1.8 [−3.8, −0.2]* | −0.8* | −679* | −0.7* |
| MuSiQue | t50 | −0.6 [−4.1, +2.2] | −1.3 [−3.1, +0.3] | −0.7* | −620* | −0.4* |
| MuSiQue | x50 | **−6.5 [−12.8, −0.6]\*** | **−7.4 [−11.3, −3.9]\*** | −2.2* | −2,520* | −2.1* |
| MuSiQue | o50 | **−8.6 [−15.6, −2.0]\*** | **−12.8 [−17.4, −8.5]\*** | −2.7* | −3,288* | −2.8* |
| PopQA | t25 | **+5.3 [+1.2, +10.1]\*** | 0.0 | −0.6* | −357* | −0.5* |
| PopQA | t50 | **+3.7 [+0.4, +8.0]\*** | 0.0 | −0.5* | −253* | −0.4* |
| PopQA | x50 | **+11.4 [+4.8, +18.8]\*** | 0.0 | −1.4* | −736* | −0.9* |
| PopQA | o50 | +5.7 [−1.7, +13.3] | 0.0 | −1.9* | −1,164* | −1.3* |

### Which searches does the gate remove?

The oracle "useful" label lets us count useful and wasted follow-up searches. The totals below cover the three
multi-hop test sets (300 questions). These are trajectory-level counts, because a gated run can phrase its later
queries differently.

| Method | useful follow-ups kept | wasted follow-ups | wasted removed vs IRCoT |
|---|---:|---:|---:|
| IRCoT | 158 (100%) | 793 | – |
| t75 (title) | 148 (94%) | 649 | 18% |
| t50 (title) | 142 (90%) | 573 | 28% |
| t25 (title) | 135 (85%) | 511 | 36% |
| x50 (text) | 94 (59%) | 297 | 63% |
| o50 (off) | 69 (44%) | 230 | 71% |

On PopQA, a single-hop dataset, IRCoT made 251 follow-up searches and exactly one of them found a gold
paragraph. Every gate variant kept that one.

## 5. Findings

1. **Gate v1 with the title check meets the Phase 2 goal.** It removes 18–30% of searches per dataset with no
   significant F1 loss on any dataset: t25 averages 38.2 F1 vs IRCoT's 35.4. Recall drops by at most 1.8 points
   (significant only on MuSiQue, for t25 and t75). It keeps 85–94% of the useful follow-up
   searches while removing 18–36% of the wasted ones. Every saving is significant on every dataset. The gate needs
   no training, no logprobs and no extra LLM call: only scores the vector index already returns and a string match
   against collected titles.

2. **The new-entity check is what makes gating safe on multi-hop questions, and its exact definition matters.**
   Text vs title vs off is the cleanest result in this phase. The slide-12 text check fires on only 8–18% of
   decisions, because the bridge entity has nearly always already appeared in a collected passage. So x50 behaves
   almost like no entity check (o50). It drops 4.5–7.4 recall points on every multi-hop dataset and 6.5 F1 on
   MuSiQue. The title check fires on 47–74% of decisions and recovers almost all of that recall. On dev the
   text check had carried no signal (P(useful) 15% vs 14%), and the test results agree.

3. **Similarity thresholds alone are not enough, and the reason is visible in the data.** Top-1 and gap separate
   useful from wasted searches only weakly on multi-hop data (AUC ~0.45–0.5 on HotpotQA/MuSiQue). A confident
   last search says the current hop is answered. It says nothing about whether the next hop's entity has been
   retrieved. Where retrieval is essentially single-hop (PopQA), the similarity signal is strong (AUC 0.10). There
   the aggressive gates are best: x50 gets +11.4 F1 with 40% fewer searches, almost matching FLARE (67.1 vs 68.4)
   without needing token probabilities.

4. **Gating sometimes *improves* F1. Fewer distractors help a 3B reader.** t25 on HotpotQA (+5.2) and every gate on
   PopQA score above IRCoT, at the same or lower recall. Skipped searches mostly mean fewer off-topic paragraphs in
   the 15-paragraph prompt: 10.2 paragraphs on average for IRCoT, 8.7 for t25, 6.9 for x50. The same effect is why
   OneR is strong on HotpotQA and PopQA (Phase 1). So "retrieve less" is not only a cost saving: with a small
   generator, extra retrieval is often harmful.

5. **Where the cost actually goes — a database-side observation.** With a flat FAISS index over ~10k passages held
   in memory, a search costs **~16 ms**, under 1% of a question's 5–10 s. Here the latency and token savings come
   almost entirely from *shorter prompts*, not from the skipped searches themselves. Token savings (−8% for t25)
   are smaller than search savings (−23%) because generation and the fixed prompt dominate. In a deployed system
   where each search is a network round-trip to a vector DB over millions of vectors, often followed by a
   cross-encoder re-ranker (50–200+ ms per search), the per-search saving grows directly with the number of searches
   removed. Phase 3's index study (Flat / HNSW / IVF-PQ, top-k) is the place to quantify this.

6. **Comparison with the learned and confidence-based alternatives.** Self-RAG's reflection tokens (Phase 1)
   requested retrieval on 96–100% of questions, so in our setting they did not save retrieval at all. The FLARE-style
   gate saves about as many searches as x50 (−45%), but with the same recall penalty on multi-hop data
   (−9 to −11 points) and it needs token logprobs. Gate v1-title gives the best accuracy/cost balance among the
   multi-step methods: highest mean F1 of any method with recall within 1 point of IRCoT. It saves less retrieval
   than FLARE, so it doesn't dominate on cost alone.

7. **On the selection rule.** The pre-registered rule averages F1 over datasets, and so it selected x50: its PopQA
   gain (+6.7 dev) hid its MuSiQue loss (−7.6 dev). We report x50 as the selected configuration and keep the
   rule as fixed. A per-dataset non-inferiority rule ("no dataset loses more than 2 F1 on dev") would have selected
   t50 on dev without looking at test data: dev Δ F1 0.0 / 0.0 / +1.3 / +3.3. We recommend that rule for future
   phases, and t25/t50 as the operating points. This is a post-hoc observation and should be read as such.

## 6. Caveats

- **Sample size.** 100 test questions per dataset: F1 CIs are about ±8–10 points, so most F1 differences
  are trends. The search, token and latency savings and the recall losses are significant (paired bootstrap).
- **Small calibration set.** Thresholds come from 30 dev questions per dataset (79–97 search steps each).
  Percentile thresholds transfer well across datasets here, but they would need re-calibration for a new index or
  embedding model.
- **The "useful" label** only counts gold *titles*. A search that re-retrieves a gold paragraph in a better
  position, or helps the model rephrase, scores as wasted. Gold recall is measured within the 15-paragraph budget.
- **Entity extraction** is a capitalisation heuristic. Lower-case bridge entities ("the river", dates, numbers)
  are invisible to it. An NER model or the index's own title list would be the next step.
- **Same generator, same corpora, same pooled-corpus caveats as Phase 1** (Llama 3.2 3B, ~6–12k passages per
  multi-hop corpus, 575 PopQA passages).

## 7. Reproduce

```bash
./scripts/run_phase2.sh                                    # analyze → 6 dev configs → select → 5 test configs
python scripts/summarize.py --split test                   # tables + figures
python scripts/compare.py --split test --others gaterag__x50 gaterag__t50 gaterag__t25 gaterag__t75 gaterag__o50
```

Note: `run_phase2.sh` originally read the selected configuration back with a bash here-string. macOS's bash 3.2
split it wrongly, and every test run failed at start-up. The script now parses with parameter expansion. The dev
stage was unaffected, and the selection was the same before and after the fix (`results/phase2/selected.json`).

## 8. What this sets up for Phase 3

- **Gate v2 (learned).** All signals plus the oracle "useful" label are logged for every follow-up search: 351 dev
  steps, and several thousand more on test, which must not be used for training. Candidate features ranked by dev
  signal: title-entity flag, coverage (AUC 0.84 on 2Wiki), top1, step index, collection fill.
- **Index co-design.** Rerun t25/t50 with HNSW and IVF-PQ. Approximate search shifts the score distributions
  that the percentile thresholds rely on, and this tests whether recall losses from approximate search compound with
  gating. Also vary K and dense vs hybrid (RRF) retrieval.
