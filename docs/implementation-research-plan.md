# Independent implementation research and plan

Research review date: November 29, 2026. Status: proposed experimental specification; no algorithm implementation or benchmark experiment has been run.

## Purpose and independence

Our question remains: **can a multi-hop RAG system spend fewer total tokens while preserving answer quality by deciding when to stop searching?** Latency is a separate outcome. Explaining early stopping errors helps us design and evaluate the controller; diagnosis alone does not establish efficiency.

We will write our own implementation. The teammate's GateRAG code will not be imported, copied, wrapped, or used as a dependency. Public papers, authors' reference implementations, official benchmark scorers, and standard libraries can inform our independent implementation, with attribution and license checks. There is no GateRAG dependency or requirement to wait for a teammate's code.

The earlier dataset suggestion was provisional, based on the presentation and available supporting-fact annotations. It was not the result of a completed dataset comparison. A model has not been selected or validated. The recommendations below explain the proposed choices and the checks that could change them.

## Findings that change the implementation plan

| Finding | Practical consequence |
| --- | --- |
| Confidence in the current answer and benefit from another search are different predictions. | Do not call a confidence threshold an estimate of search value. |
| TASR supplies a small, explicit stability-and-margin rule and public replay code. | Start with an auditable inexpensive comparator, rather than an arbitrary self-reported confidence prompt. |
| HALT's paper reports reduced loops and latency but a net increase in raw tokens in its cost analysis. | Evidence verification must earn back its own cost; fewer searches alone cannot meet our token objective. |
| Stop-RAG's published reward measures answer quality without an explicit token penalty. | Reproduce its quality-oriented value rule separately from a cost-penalized extension. |
| Sufficient Context validates a context-sufficiency signal and selective answering, rather than an iterative retrieval stopping policy. | Repeatedly using that signal to stop retrieval is our adaptation, not an exact reproduction. |
| An inspected HALT reference path passes a gold answer into a verifier prompt, including when generated claims are selected. | Audit data flow and implement a strict runtime/evaluator separation; do not assume public code is deployment-safe. |

These findings come from full-text readings of TASR, HALT, Stop-RAG, Sufficient Context, and three evaluation/budget papers, plus inspection of the authors' repositories. They establish useful implementation foundations, not a universal winning method or a completed empirical validation. Sources and exact inspected code are listed below.

## Dataset selection

Select datasets for the decision being studied: several facts must be gathered, partial evidence must be observable, and we must be able to evaluate both answers and evidence. Convenience alone is insufficient.

| Candidate | What it lets us check | Proposed role and limitation |
| --- | --- | --- |
| HotpotQA distractor | Answers and sentence-level supporting facts; a bounded per-question candidate pool. | First controlled experiment. Useful for separating stopping from a large-corpus retrieval failure. Its pool is easier than open-domain search and allows shortcuts. |
| MuSiQue-Ans | Connected 2–4-hop questions, decompositions, and supporting paragraphs. | Required harder confirmation before a broad claim about multi-hop efficiency. Use the answerable version first. |
| 2WikiMultihopQA | Evidence paths and supporting facts; official evaluation supports entity aliases in the updated release. | Additional replication or a replacement if MuSiQue setup is blocked; lower priority than the first two. |
| HotpotQA fullwiki / a documented shared corpus | Search failures and irrelevant results from a much larger corpus. | Later external-validity experiment. A bounded candidate-pool result must not be described as full-Wikipedia retrieval. |

Use original benchmark releases and official scorers where practical. Preserve question IDs, document titles, sentence IDs, aliases, dataset version, download checksum, and licensing information. A processed mirror is acceptable only after verifying its mapping and annotations against the original. Do not reorder evidence using gold supports at runtime.

**Proposed progression:** HotpotQA for the first controlled study, MuSiQue-Ans for confirmation, then a documented larger corpus. The dataset itself is not evidence that the method works.

**Data separation:** assign questions to partitions before constructing trajectories or claim–sentence examples. All states, generated candidates, and verifier pairs from a question stay in one partition. Keep distinct controller-training, calibration, threshold-selection, and final-evaluation questions. Audit exact duplicates and, where available, related source-question groups. MuSiQue's authors specifically warn about seed single-hop question overlap; respect their released exclusion IDs if using those seed datasets.

Suggested initial scale, subject to the measured inference budget:

- A 50-question development-only model/pipeline check, followed by a 200-question engineering pilot. Neither supports a claim of preserved quality.
- About 1,000 training questions for an initial learned controller, with a learning-curve check before enlarging it.
- About 1,000 separate calibration questions and 500 separate threshold-selection questions drawn from training data. Small calibration sets are a particular concern for per-round isotonic fitting.
- An initial 1,000-question held-out development-set evaluation, enlarged if the paired uncertainty cannot resolve the chosen quality tolerance. Describe this as a held-out subset of the public development set, not the official hidden test set.

Publish the sampling seed, question-ID manifests and exclusion rules. These counts are proposed budgets, not values established as optimal by the literature. Once held-out outcomes are inspected, additional design work requires a fresh final-evaluation split.

Sources: [HotpotQA official site](https://hotpotqa.github.io/), [MuSiQue official repository](https://github.com/StonyBrookNLP/musique), [2Wiki official repository](https://github.com/Alab-NII/2wikimultihop).

## Model selection

We need access to token probabilities, reproducible decoding, controllable prompts, and enough multi-hop ability for extra retrieval sometimes to help. We also need a setup that fits the actual allocated hardware, including the verifier and value controller. The allocation announcement does not identify a GPU or guarantee its availability.

| Candidate | Reason to consider it | Selection condition |
| --- | --- | --- |
| Qwen2.5-7B-Instruct | Open weights and tokenizer, documented inference support, and alignment with HALT's 7B-agent experiments. | Preferred first common-pipeline candidate if the memory and throughput check succeeds. This is a reproducibility choice, not a claim that it is the best current model. |
| Qwen2.5-3B-Instruct | Matches HALT's smaller host/verifier family and makes development cheaper. | Smaller fallback or scale comparison. Its official license is `qwen-research`, unlike the 7B card's Apache 2.0 license. |
| Llama-3.1-8B-Instruct | Matches Stop-RAG's reported generator family. | A paper-specific reproduction configuration or later second-model check, subject to access, license, and resource requirements. |

Run the same development questions through no-retrieval and fixed-depth variants. Record answer quality, useful and harmful additional retrieval, parsing success, probability availability, tokens, peak memory, and latency. Select a model before final evaluation. If the model fails even with sufficient context, improve the answering pipeline before studying stopping. If it answers almost everything without search, choose a harder evaluation setting rather than claiming large stopping gains from unnecessary retrieval.

Use the official chat template, explicit generation settings, and pinned model/tokenizer revisions. Prefer an unquantized reference run if resources permit; otherwise specify the quantization and calibrate that exact configuration. Changing weights, precision, prompt, or inference engine can change confidence signals and requires another calibration check. Do not transfer a threshold as if it were a universal probability guarantee.

HALT's README reports at least 24 GB for its 3B agent/verifier configuration and at least 48 GB or a two-GPU split for 7B; these are that release's requirements, not a guarantee for our stack. Training Stop-RAG was reported on four H100s. We will measure feasibility before promising a single-GPU reproduction.

Sources: [Qwen 7B card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [Qwen 3B card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [Llama 8B card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [HALT requirements](https://github.com/Noverse0/HALT#requirements), [Stop-RAG setup](https://github.com/chosolbee/Stop-RAG).

## Shared experimental system

Use two clearly labeled tracks. **Reference checks** verify our interpretation against the authors' explicit rules, prompts and cached artifacts where available. **The common-pipeline comparison** holds the question set, generator, retriever, candidate pool, context budget, continuation policy, answer format, and maximum rounds fixed. Porting a method to that pipeline is an adaptation when those components differ from the paper.

For the first controlled comparison, use BM25 over each question's supplied candidate paragraphs, preserve title/sentence provenance, and expose only retrieved passages to the generator. The local-pool condition is deliberately bounded. Dense retrieval and vector-index engineering come after a working stopping comparison.

The independent loop will retrieve, update accumulated evidence, produce a short candidate answer where required, and ask a pluggable stopping policy for STOP or CONTINUE. Continuing uses the same question/evidence-conditioned follow-up-query mechanism for every policy. Cap the first common-pipeline study at five retrieval rounds; fixed 1, 3, and 5 are comparators. An author-specific reproduction retains that paper's own horizon and retrieval process.

Define one immutable runtime state containing the question, available evidence, previous/current generated answers, available token statistics, round and remaining budget. Gold answers, supporting-fact flags, oracle completeness and future states belong to a separate evaluator/training interface. Gold corpus text may be an ordinary retrievable document; its designation as gold must be hidden.

Do not force every policy to pay for an unnecessary answer probe just to make overhead look equal. Run both an instrumented matched-trace analysis and actual policy-specific executions. If a policy needs a draft answer each round, charge it; a fixed-depth system can answer only at its chosen depth. If the stopping policy returns its existing draft, do not charge an imaginary final generation; if a new final answer is generated, charge it.

IRCoT supplies a well-established reference for interleaving reasoning and retrieval, with public prompts and code. Our shorter explicit-query loop is an IRCoT-inspired adaptation unless its original algorithm and prompts are reproduced. FlashRAG is a useful modular reference, not a reason to silently inherit all its defaults. Sources: [IRCoT code and prompts](https://github.com/StonyBrookNLP/ircot), [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG).

## Method A  Answer stability and calibrated confidence

**Plain language:** stop when the answer repeats and the model's answer-token signal passes a calibrated threshold.

The reference is *TASR: Training-Free Adaptive Stopping for Iterative Retrieval* [[Kie26]](https://doi.org/10.48550/arXiv.2606.13814), sections 3–4, and its [released code](https://github.com/JSBAICenter/TASR). Its predicate requires consecutive normalized answers to match and the calibrated margin to be strictly greater than 0.25. The first possible stop is round two. It uses a first-answer-token margin, not average answer confidence. Its original loop reveals a fixed ranking incrementally, unlike our proposed follow-up-query loop.

Implementation sequence:

1. Require an explicit answer boundary and capture the first non-whitespace answer-token position. Preserve generated token IDs and character offsets so token-boundary cases can be inspected.
2. Obtain the top-two log probabilities at that position. The margin is the first minus the second. Use unprocessed logits/log probabilities with explicit decoding controls; distinguish them from generation scores altered by penalties or sampling processors.
3. Normalize answers with the official answer-scoring normalization and compare consecutive answers exactly. Semantic similarity is a separate variant.
4. Fit a correctness calibrator per round on calibration questions only, then freeze it. Reproduce isotonic fitting for the reference rule; compare a sigmoid alternative on development data because isotonic can overfit small samples. Select alternatives without looking at final evaluation outcomes.
5. Report the published 0.25 rule separately from our validation-selected threshold. In our deployable variant, missing probabilities, malformed answers or an empty answer disable early stopping for that round. This differs from a released-code fallback discussed in the audit below.

Validation: compare normalization, answer-position extraction, calibrated values and first-stop rounds with hand-worked cases and author artifacts. Check missing top-two probabilities, repeated wrong answers, whitespace-only output and the round cap. Plot calibration by round and at actual selected stopping states. Confidence calibration is not a guarantee of future search benefit.

Cost: the predicate itself is cheap, but generating answer probes at every round may be expensive relative to answering once at fixed depth. Returning log probabilities is not another generation call; retaining or recomputing them can still incur processing cost.

Supporting implementation guidance: [Transformers generation outputs](https://huggingface.co/docs/transformers/main_classes/text_generation), [scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html).

## Method B  Evidence completeness

**Plain language:** identify what facts the question needs, and stop only when retrieved evidence supports all of them.

The closest direct stopping reference is *HALT: Verification-Aware Stopping for Retrieval-Augmented Search Agents* [[Roh26]](https://doi.org/10.48550/arXiv.2608.02009), section 3 and appendices. Its default rule accumulates claim–sentence labels and stops when every expected claim has a MATCH. The verifier is a fine-tuned Qwen2.5-3B model with three labels, not simply a generic yes/no prompt. The public repository includes training scripts and a released adapter.

Implementation sequence:

1. Generate a structured list of required claims from the question alone. Keep unknown intermediate entities explicitly unresolved. Save the prompt, raw output, parsed claims and parsing failures. Our variable-length claim list supports harder multi-hop questions; it differs from the inspected release prompt's exactly-two-hop instruction.
2. Score unmatched claims against newly retrieved evidence using MATCH, PARTIAL and NULL. For the reference-style verifier, use the documented label likelihood scoring and original prompt/schema. A base model given a generic prompt is a separately named baseline, not HALT.
3. Accumulate the strongest label per claim; stop only when the nonempty claim set is fully matched. A missing, empty or malformed claim list must not cause a successful stop. Cache only already-computed claim–evidence pairs and count all actual scoring passes.
4. Validate the released adapter's training question IDs against our held-out questions before using it. If provenance cannot establish separation, train a verifier using our training partition or treat the adapter result as exploratory. Gold claims may be used for a labeled diagnostic ceiling, never the deployable result.
5. Keep contradiction handling explicit: the original cumulative rule does not establish that later contradictions invalidate earlier MATCH decisions. An added contradiction check is another variant with its own cost.

Before full evaluation, manually audit generated requirements and verifier decisions on development questions, including multi-sentence support, missing bridge facts, comparison questions, wrong entity identities and short evidence. Benchmark support labels and same-page negatives are imperfect proxies for logical sufficiency. Report claim omission separately from verification failure.

Also implement a simpler whole-context sufficiency comparator using the rubric in *Sufficient Context: A New Lens on RAG* [[Jor24]](https://doi.org/10.48550/arXiv.2411.06037), section 3 and appendix C. It asks whether the question can be answered from the context, without gold answers. Using a current open model and turning that verdict into repeated stopping is an adaptation. Check the complete accumulated context rather than assuming one independently sufficient chunk captures a multi-hop chain. Validate labels and failure cases before calling its verdict reliable.

Cost: include claim generation, every verifier prompt/label score, context rereading, retries and final answering. Report processed verifier tokens even for likelihood scoring with no generated text. HALT's token analysis is a warning that this method may improve latency while losing on our primary token objective.

Sources: [HALT code](https://github.com/Noverse0/HALT), [released adapter](https://github.com/Noverse0/HALT/releases/tag/v1.0.0), [Sufficient Context repository](https://github.com/hljoren/sufficientcontext).

## Method C  Continuation value and explicit token cost

**Plain language:** predict whether continuing the search will improve the eventual answer enough to justify the additional work.

The implementable starting point is *Stop-RAG: Value-Based Retrieval Control for Iterative RAG* [[Par25]](https://doi.org/10.48550/arXiv.2510.14337), sections 3–5 and appendix B, with [official code](https://github.com/chosolbee/Stop-RAG). It learns STOP and CONTINUE values from full trajectories using forward-view Q(lambda) targets. Its reported controller uses DeBERTa-v3-large and two value heads. Gold answers supply offline training rewards, not runtime features. The original terminal reward is answer F1; adding token charges changes the method.

Implement in two stages:

1. **Quality-oriented reference:** independently implement the state encoding, continuous value targets, two heads and first-stop margin rule. Generate forced-continuation training trajectories, score answer candidates at prefixes using the official answer metric, and preserve question-level splits. The paper specifies eight answer trials per state. Record the actual sampling configuration and number of distinct outputs; eight identical greedy calls do not provide eight useful independent samples. Check Q(lambda) targets against hand-computed short trajectories before training.
2. **Our cost-aware extension:** train values for terminal answer quality minus future normalized token cost. Use a separate symbol beta for the token price, so it is not confused with Q(lambda)'s return-mixing parameter. One possible explicit objective is `U = terminal_F1 - beta * future_tokens / token_scale`. STOP includes any still-required final answer cost; CONTINUE includes the next iteration and future controller/answering costs. Charge each operation exactly once. The decision already paid for is a sunk cost at that state, but future controller evaluations must appear in continuation returns and all controller work must appear in reported totals.

Sweep beta and the stop margin on validation data to obtain a quality–cost frontier. Do not assign a token price after inspecting final test results. The runtime network receives only currently available state and, for the cost-aware variant, remaining budget/observed cost features. It never receives gold F1, future answer quality, or actual future token counts.

A one-step improvement predictor is an optional cheaper baseline, not an equivalent replacement for a multi-step value controller: a bridge retrieval may have no immediate answer gain but enable the following step. Keep future trajectory outcomes as offline labels and upper-bound diagnostics.

Offline cost is material: 1,000 questions × 5 prefixes × 8 answer trials means up to 40,000 answer-probe generations, before query generation or training. Measure a small batch first, budget trajectory construction and training separately, and use learning curves. Fewer trials, a smaller encoder, a changed horizon or different reward are documented adaptations. A single recorded trajectory provides limited transition diversity; confirm the selected policy in live runs.

The newer *Inference-Time Budget Control for LLM Search Agents* [[Fan26]](https://doi.org/10.48550/arXiv.2605.05701) is useful for hard-budget design, but its full-text specification leaves parts of its heuristic scoring and guards unspecified and provides no code URL in the text inspected. It is not our primary reproduction target or proof of a learned expected-benefit estimator.

## Evaluation and total cost

Compare fixed depths 1, 3 and 5, no retrieval, answer-stability alone, calibrated confidence/stability, whole-context sufficiency, generated-claim coverage, and the quality-oriented/cost-aware value controllers. Add a random-stop schedule fitted on validation to approximate a comparable depth/budget distribution. It is a simple additional baseline, not a claimed reproduction of a cited paper. Apply the schedule unchanged on held-out questions and report its realized costs.

Use official answer EM/F1. Report available support recall separately from answer correctness: a correct answer can come from model memory, and annotated supports need not enumerate every valid proof. Describe a premature stop by both evidence coverage at stopping and whether later recorded continuation could recover answer quality. Later recovery is a hindsight diagnostic, not an input to the policy.

For each policy and operating point, record:

- Total input and output tokens for each model, broken down into query generation, intermediate reasoning, drafts, claim generation, verification, final answering and retries.
- Encoder/verifier processed tokens and number of forward passes, including repeated prefixes. Also report a per-model ledger; tokens from differently sized models are not equal compute or equal dollars.
- Retrieval calls, retrieved unique documents, context size, controller calls, truncation, parsing failure, error and forced-budget-stop rates.
- Mean and p95 actual end-to-end latency, throughput conditions and peak GPU memory. Separate these from any token-equivalent or replay estimate.
- Offline data collection, calibration and training costs, plus amortized cost only for an explicitly stated deployment volume.

Cached replay is appropriate for checking first-stop choices on fixed trajectories. Replay must reveal only the current prefix and charge the work the policy requires. It does not itself measure realized live latency or saved GPU time. Validate selected configurations by actually executing stopping in the running loop.

Select thresholds on validation only, then report held-out quality and realized token cost. Report full frontiers rather than only the most favorable setting. Use paired question-level bootstrap intervals for quality and token differences. Choose and record an acceptable quality loss before final evaluation; a working proposal is one F1 point, with EM reported as a separate guardrail. If the confidence interval cannot resolve that tolerance, report the result as inconclusive rather than treating a nonsignificant difference as proof of equal quality. Expand evaluation when justified by uncertainty, not to repeatedly search for significance.

Measure latency after warmup under the same hardware, batching/concurrency, context limits and cache settings. Distinguish offline response caching from inference prefix caching; the latter can reduce prefill work without reducing logical prompt-token counts. Repeat live timings in randomized policy order. Pin package versions, model revisions, prompts, seeds, retriever parameters and index fingerprints. Seed setting alone does not guarantee reproducibility across engines or hardware.

Methodology sources: *Evaluating Confidence-Gated Retrieval with Matched Trajectory Replay* [[Chh26]](https://doi.org/10.48550/arXiv.2608.26846), and *When Should Active RAG Retrieve? A Budget-Aware Evaluation of Utility, Calibration, and Cost* [[Qia26]](https://doi.org/10.48550/arXiv.2607.24010). The latter evaluates a one-shot retrieval decision; its accounting/frontier principles inform our design but do not establish sequential stopping performance.

Engineering sources: [threshold tuning guidance](https://scikit-learn.org/stable/modules/classification_threshold.html), [chat templates](https://huggingface.co/docs/transformers/chat_templating), [PyTorch reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html), [PyTorch benchmarking](https://docs.pytorch.org/docs/2.15/benchmark_utils.html), [vLLM prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

## Implementation milestones and acceptance checks

| Order | Work | Evidence needed to proceed |
| --- | --- | --- |
| 1 | Freeze the research specification and source provenance. | Every method has a named prediction target, runtime inputs, reference, explicit deviations, cost ledger and failure behavior. |
| 2 | Inspect available compute and run the development-only model/data feasibility check. | Confirmed hardware, accessible model, stable output/probability capture, memory fit and useful retrieval gains. |
| 3 | Build the independent loop, official evaluation adapters and token recorder. | Gold-data isolation test; scorer parity examples; accurate cost totals; deterministic prefix/first-stop replay checks. |
| 4 | Run fixed-depth trajectories and a hindsight opportunity analysis. | Some questions can finish sooner, and estimated avoidable work is large enough to plausibly pay for a controller. If not, fix the task/pipeline before adding complexity. |
| 5 | Implement Method A, then Method B and the simple sufficiency comparator. | Rule/prompt/scoring parity checks, manual development audit, frozen calibration and explicit overhead. |
| 6 | Build offline value targets, then implement Method C's reference and cost-aware variant. | Hand-checked returns, question-disjoint training, resource budget, learning curve and validation frontier. |
| 7 | Freeze settings and perform held-out live comparisons. | Measured total cost and paired quality uncertainty, with all failed cases retained in results. |
| 8 | Confirm on MuSiQue-Ans and a second model or larger corpus as resources permit. | Clearly distinguish frozen transfer from separately recalibrated settings; report failures as well as gains. |

Proposed independent components are dataset adapters, retriever, model client, trajectory runner, stopping policies, token/latency recorder, and evaluator. These are a design outline, not existing modules. Important tests cover scientific validity: hidden-gold access, question overlap, official metric parity, answer-position extraction, missing-signal handling, cost double counting, value-target arithmetic and online/replay stop agreement.

The immediate next work is milestones 1–2, followed by the measured fixed-depth opportunity check. We should not start with expensive controller training or claim that any stopping method is already a proven token saver in our setup.

## Reference code audit

This audit records inspected public source, not teammate code. The observations below are bounded to those files and versions. No authors' reproduction scripts were executed during this review. Before implementation, pin repository commits and store the inspected file hashes in a provenance manifest.

| Source | Checked behavior or gap | Consequence for our implementation |
| --- | --- | --- |
| [TASR margin extraction](https://github.com/JSBAICenter/TASR/blob/main/src/run_instrumented_with_logprobs.py) | Locates the token after literal `Answer:`, skips whitespace, requests top log probabilities. | Match token-position semantics in reference checks; test unusual token boundaries. |
| [TASR calibration](https://github.com/JSBAICenter/TASR/blob/main/src/enrich_lp.py) | Per-round isotonic on exact-match labels; missing margins default to 0.5 in prediction. | The paper does not fully describe this fallback. With a 0.25 cutoff it can enable a stop; our fail-closed variant must be separately labeled. |
| [TASR rule table](https://github.com/JSBAICenter/TASR/blob/main/src/exp_headline_table.py) | Normalized consecutive-answer equality, round > 1, strict calibrated margin > 0.25. | Reproduce strictness, normalization and first eligible round. |
| [HALT verifier path](https://github.com/Noverse0/HALT/blob/main/scripts/halt_verifier_trajectory_stopping.py#L393) | `analyze_one` reads `answer = gold["answer"]`; `score_pair` passes it through `build_user_content` into `Answer candidate:`. Selecting generated claims does not replace that value in this inspected function. | The generated-claims option alone does not establish gold-free inference in this path. Use an interface without gold fields and inspect logged prompts. This finding does not establish that every HALT experiment uses the same path. |
| [HALT reproduction wrapper](https://github.com/Noverse0/HALT/blob/main/scripts/reproduce_paper.sh#L109) | Its generated-claim verifier step invokes the above script with the gold JSON and generated claims. | Do not execute this wrapper blindly as our deployable baseline. |
| [HALT generated claims](https://github.com/Noverse0/HALT/blob/main/scripts/halt_generate_expected_claims.py) | The inspected prompt asks for exactly two hops, while our confirmation dataset includes longer chains. | Preserve it only for an explicitly labeled reference setting; variable-length generated requirements are an adaptation. |
| [HALT label scoring](https://github.com/Noverse0/HALT/blob/main/scripts/halt_verifier_trajectory_stopping.py#L300) | Scores each label plus EOS using mean token log likelihood; repeated full prompts incur work. It also caps/suppresses candidate sentences. | Match scoring in reference checks, count all passes, audit truncation and short-evidence exclusions. |
| [Stop-RAG training](https://github.com/chosolbee/Stop-RAG/blob/main/src/train/stop_rag_train.py) | Question plus evidence encoding, two heads, forward-view Q(lambda) targets. | Use continuous value targets; a yes/no judge is not this method. |
| [Stop-RAG threshold selection](https://github.com/chosolbee/Stop-RAG/blob/main/src/test/stop_rag_find_best.py) | Chooses the first state whose STOP-minus-CONTINUE score exceeds a threshold; selects the best provided checkpoint/threshold by mean target metric. | The code clarifies validation selection omitted in the paper's narrative; our cost-aware selection uses a distinct objective. |
| [Stop-RAG dataset wrapper](https://github.com/chosolbee/Stop-RAG/blob/main/scripts/dataset.sh), [label builder](https://github.com/chosolbee/Stop-RAG/blob/main/src/train/preprocessing/compute_labels.py), [splitter](https://github.com/chosolbee/Stop-RAG/blob/main/src/train/preprocessing/split_data.py) | Inspected wrapper extracts 10-round prefixes but does not pass that horizon to a label builder defaulting to 8. The splitter defaults to train/eval 0.8/0.1 while asserting their sum is 1. | Use explicit consistent horizon/split settings and test full construction rather than trusting default script execution. |
| [Stop-RAG reward sampling](https://github.com/chosolbee/Stop-RAG/blob/main/src/train/preprocessing/compute_metrics.py) | Repeats prompts eight times; default temperature is 0. | Record sampling explicitly; do not interpret identical greedy repetitions as independent uncertainty estimates. |
| [Sufficient Context release](https://github.com/hljoren/sufficientcontext) | Inspected repository contains a README and figures; the paper appendix supplies the autorater prompt. | Do not promise a complete executable stopping-policy release from this repository. |

Inspected Git blob hashes for the most consequential files:

- TASR margin extraction: `bd73bd1c479df294e774141f203ee2a5cc735b0a`.
- TASR calibration: `2ca9228747fed8e8e502da601e77035c4707f8b5`.
- HALT verifier trajectory: `487be541bd4ac89f7a522acce4227af419375d2b`.
- HALT reproduction wrapper: `b02c24cd5881e595bd20522ad7619ef64d56d65a`.
- Stop-RAG training: `ae817e43f066b688df82e491c846a2c8259d49ff`.
- Stop-RAG label builder: `884a6f7adb42ee0ff90e31ba2313c158aa9a39f8`.
- Stop-RAG reward sampling: `8a977bdde2f22d791ff73b33b4fbda230c34f4d4`.

The additional literature search is retained in [our Undermind workspace](https://app.undermind.ai/projects/63315be9-fefa-4fb4-90d0-619b4d922133?path=%2FImplementing%20and%20evaluating%20cost%20efficient%20stopping%20in%20multi%20hop%20RAG). Its 186 ranked candidates are discovery results; the full-text audit above covers the seven named papers, not all search hits.
