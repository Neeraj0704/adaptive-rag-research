"""All retrieval policies compared in the project (slide 13).

  NoR       - no retrieval, CoT reader only
  OneR      - one search with the question (K = 15), CoT reader
  IRCoT     - reason one sentence -> search with that sentence -> repeat (Trivedi et al.)
  FLARE     - adaptive: search only when the look-ahead sentence has a low-confidence token
  SelfRAG   - released Self-RAG 7B, retrieves on demand, critique-token reranking (Asai et al.)
  GateRAG   - IRCoT loop + database-aware gate before every follow-up search  (ours, Phase 2)

Every method returns one record with the prediction, the passages it collected
(in retrieval order) and its full cost: searches, LLM calls, tokens, latency.

`gold_titles` is passed in ONLY to label each search as useful/useless in the
logs (training data for Gate v2 in Phase 3). No decision ever reads it.
"""
from __future__ import annotations

import math
import re
import time

from .gate import GateV1, compute_signals
from .index import Retriever
from .llm import LLM, CostMeter
from .prompts import SYSTEM, extract_answer, first_sentence, has_answer, qa_user_message

STOP = ["\n\n", "---", "Question:", "Wikipedia Title:"]


class Collection:
    """Paragraphs collected so far, de-duplicated, capped at the 15-paragraph budget."""

    def __init__(self, cap):
        self.cap, self.items, self.pids = cap, [], set()

    def add(self, hits):
        new = []
        for h in hits:
            if len(self.items) >= self.cap:
                break
            if h.pid not in self.pids:
                self.pids.add(h.pid)
                self.items.append(h)
                new.append(h)
        return new

    @property
    def full(self):
        return len(self.items) >= self.cap

    @property
    def titles(self):
        return [h.title for h in self.items]


def _norm_title(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


class Method:
    name = "base"

    def __init__(self, cfg, retriever: Retriever):
        self.cfg, self.ret = cfg, retriever
        self.meter = CostMeter()
        self.llm = LLM(cfg["llm_model"], cfg["llm_host"], cfg["num_ctx"], cfg["temperature"], self.meter)

    # ---- bookkeeping -------------------------------------------------------
    def _begin(self):
        self.meter.__init__()
        self.ret.reset_counters()
        self._t0 = time.time()

    def _finish(self, q, prediction, raw, collected_titles, steps=None, **extra):
        return {
            "qid": q["qid"], "question": q["question"], "prediction": prediction, "raw_output": raw,
            "retrieved_titles": collected_titles, "steps": steps or [],
            "n_searches": self.ret.n_searches, "llm_calls": self.meter.llm_calls,
            "prompt_tokens": self.meter.prompt_tokens, "completion_tokens": self.meter.completion_tokens,
            "total_tokens": self.meter.prompt_tokens + self.meter.completion_tokens,
            "latency": time.time() - self._t0, "llm_time": self.meter.llm_time,
            "search_time": self.ret.search_time, **extra,
        }

    # ---- shared reader -----------------------------------------------------
    def read(self, question, paragraphs):
        prompt = self.llm.chat_prompt(SYSTEM, qa_user_message(question, paragraphs), prefill="Reasoning:")
        g = self.llm.generate(prompt, max_tokens=self.cfg["reader_max_tokens"], stop=STOP)
        return extract_answer(g.text), g.text.strip()

    def next_sentence(self, question, paragraphs, cot, logprobs=False):
        prefill = "Reasoning: " + " ".join(cot) + (" " if cot else "")
        prompt = self.llm.chat_prompt(SYSTEM, qa_user_message(question, paragraphs), prefill=prefill.rstrip())
        g = self.llm.generate(prompt, max_tokens=self.cfg["max_sentence_tokens"], stop=STOP,
                              logprobs=logprobs, top_logprobs=1 if logprobs else 0)
        return first_sentence(g.text), g

    def run(self, q):
        raise NotImplementedError


class NoR(Method):
    name = "nor"

    def run(self, q):
        self._begin()
        pred, raw = self.read(q["question"], [])
        return self._finish(q, pred, raw, [])


class OneR(Method):
    name = "oner"

    def run(self, q):
        self._begin()
        hits = self.ret.search(q["question"], self.cfg["oner_k"])
        pred, raw = self.read(q["question"], hits)
        return self._finish(q, pred, raw, [h.title for h in hits],
                            top_scores=[round(h.dense_score, 4) for h in hits[:3]])


class IRCoT(Method):
    """Interleaved retrieval + CoT. Signals are computed and logged at every step
    (but never used) so the same traces serve as Gate v2 training data."""
    name = "ircot"

    def gate_decision(self, sig):
        return True, "always"

    def run(self, q, gold_titles=None):
        self._begin()
        cfg, question = self.cfg, q["question"]
        gold = {_norm_title(t) for t in (gold_titles or [])}
        coll = Collection(cfg["max_paragraphs"])
        last_hits = self.ret.search(question, cfg["k"])
        coll.add(last_hits)
        cot, steps, skipped = [], [], 0
        for step in range(cfg["max_steps"]):
            sent, _ = self.next_sentence(question, coll.items, cot)
            if not sent:
                break
            cot.append(sent)
            if has_answer(sent):
                steps.append({"step": step, "sentence": sent, "action": "answer"})
                break
            if coll.full:
                steps.append({"step": step, "sentence": sent, "action": "budget_full"})
                continue
            qv = self.ret.embed_query(sent)
            sig = compute_signals(sent, last_hits, coll.items, self.ret, qv)
            search, reason = self.gate_decision(sig)
            rec = {"step": step, "sentence": sent, "signals": sig, "reason": reason}
            if search:
                hits = self.ret.search(sent, cfg["k"], qv=qv)
                new = coll.add(hits)
                rec.update(action="search", new_titles=[h.title for h in new],
                           search_top1=hits[0].dense_score if hits else None,
                           useful=any(_norm_title(h.title) in gold for h in new) if gold else None)
                last_hits = hits
            else:
                skipped += 1
                rec.update(action="skip")
            steps.append(rec)
        pred, raw = self.read(question, coll.items)
        cot_text = " ".join(cot)
        return self._finish(q, pred, raw, coll.titles, steps, cot=cot_text,
                            cot_answer=extract_answer(cot_text) if has_answer(cot_text) else None,
                            n_skipped=skipped)


class GateRAG(IRCoT):
    """Ours: IRCoT + Gate v1 (threshold rules on vector-database signals)."""
    name = "gaterag"

    def __init__(self, cfg, retriever):
        super().__init__(cfg, retriever)
        self.gate = GateV1(cfg["gate_tau_sim"], cfg["gate_tau_gap"], cfg["gate_entity"])

    def gate_decision(self, sig):
        return self.gate.decide(sig)


class FLARE(Method):
    """FLARE-style active retrieval (Jiang et al., 2023), adapted to the CoT format:
    draft the next sentence; if any token has p < theta, search with the sentence
    (low-confidence tokens masked) and regenerate it."""
    name = "flare"

    def run(self, q, gold_titles=None):
        self._begin()
        cfg, question = self.cfg, q["question"]
        coll = Collection(cfg["max_paragraphs"])
        coll.add(self.ret.search(question, cfg["k"]))
        cot, steps = [], []
        for step in range(cfg["max_steps"]):
            sent, g = self.next_sentence(question, coll.items, cot, logprobs=True)
            if not sent:
                break
            probs = self._sentence_token_probs(g, sent)
            minp = min((p for _, p in probs), default=1.0)
            rec = {"step": step, "draft": sent, "min_prob": round(minp, 4)}
            if minp < cfg["flare_theta"] and not coll.full:
                # masked query: drop low-confidence tokens (FLARE "implicit query")
                query = "".join(t if p >= cfg["flare_mask_beta"] else " " for t, p in probs)
                query = re.sub(r"\s+", " ", query).strip() or question
                new = coll.add(self.ret.search(query, cfg["k"]))
                sent2, _ = self.next_sentence(question, coll.items, cot)
                rec.update(action="search", query=query, new_titles=[h.title for h in new])
                sent = sent2 or sent
            else:
                rec.update(action="accept")
            rec["sentence"] = sent
            steps.append(rec)
            cot.append(sent)
            if has_answer(sent):
                break
        cot_text = " ".join(cot)
        if has_answer(cot_text):
            pred, raw = extract_answer(cot_text), cot_text
        else:
            pred, raw = self.read(question, coll.items)
        return self._finish(q, pred, raw, coll.titles, steps, cot=cot_text)

    @staticmethod
    def _sentence_token_probs(g, sent):
        """(token, prob) for the generated tokens that make up `sent`."""
        out, acc = [], ""
        for tok, lp, _ in g.tokens:
            if len(acc.strip()) >= len(sent.strip()):
                break
            acc += tok
            out.append((tok, math.exp(lp)))
        return [(t, p) for t, p in out if t.strip()]


# ------------------------------------------------------------------ Self-RAG
SR_REL = ("[Relevant]", "[Irrelevant]")
SR_SUP = ("[Fully supported]", "[Partially supported]", "[No support / Contradictory]")
SR_USE = tuple(f"[Utility:{i}]" for i in range(1, 6))
SR_USE_W = (-1.0, -0.5, 0.0, 0.5, 1.0)
SR_SPECIAL = re.compile(r"\[(Retrieval|No Retrieval|Continue to Use Evidence|Relevant|Irrelevant|"
                        r"Fully supported|Partially supported|No support / Contradictory|Utility:\d)\]|</?paragraph>|</s>")


def selfrag_clean(text: str) -> str:
    # keep the first segment: text before the first support/utility/retrieval token
    text = re.sub(r"^\s*(\[(Relevant|Irrelevant)\])", "", text)
    cut = re.search(r"\[(Fully supported|Partially supported|No support|Utility:|Retrieval\]|Continue)", text)
    if cut:
        text = text[: cut.start()]
    return SR_SPECIAL.sub("", text).strip()


def _p(alts, tok):
    return math.exp(alts[tok]) if tok in alts else 0.0


class SelfRAG(Method):
    """Released Self-RAG 7B (Q4_K_M GGUF via Ollama), short-form inference.

    Deviation (documented): the paper decides to retrieve from p([Retrieval]) vs
    p([No Retrieval]) at the first position over the full vocabulary. Ollama only
    exposes the top-20 logprobs and, with the 4-bit model, these tokens are not in
    the top-20 at position 0. We therefore use the segment-level signal the model
    was also trained to emit: retrieve if it generates [Retrieval], or if at any
    position where both tokens are visible their ratio exceeds the threshold."""
    name = "selfrag"

    def __init__(self, cfg, retriever):
        super().__init__(cfg, retriever)
        self.llm = LLM(cfg["selfrag_model"], cfg["llm_host"], 4096, 0.0, self.meter)

    @staticmethod
    def prompt(question):
        return f"### Instruction:\n{question}\n\n### Response:\n"

    def run(self, q, gold_titles=None):
        self._begin()
        cfg, question = self.cfg, q["question"]
        base = self.prompt(question)
        g0 = self.llm.generate(base, max_tokens=cfg["selfrag_max_tokens"], logprobs=True, top_logprobs=20)
        ratio = None
        for _, _, alts in g0.tokens:
            pr, pn = _p(alts, "[Retrieval]"), _p(alts, "[No Retrieval]")
            if pr + pn > 0:
                r = pr / (pr + pn)
                ratio = r if ratio is None else max(ratio, r)
        emitted = "[Retrieval]" in g0.text
        retrieve = emitted or (ratio is not None and ratio > cfg["selfrag_threshold"])
        if not retrieve:
            pred = selfrag_clean(g0.text)
            return self._finish(q, pred, g0.text, [], [{"decision": "no_retrieval", "ratio": ratio}])

        hits = self.ret.search(question, cfg["selfrag_ndocs"])
        cands = []
        for h in hits:
            g = self.llm.generate(base + f"[Retrieval]<paragraph>{h.title}\n{h.text}</paragraph>",
                                  max_tokens=cfg["selfrag_max_tokens"], logprobs=True, top_logprobs=20)
            cands.append({"title": h.title, "text": g.text, **self._score(g)})
        best = max(cands, key=lambda c: c["final"])
        pred = selfrag_clean(best["text"])
        steps = [{"decision": "retrieve", "ratio": ratio, "emitted": emitted,
                  "candidates": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
                                 for c in cands]}]
        return self._finish(q, pred, best["text"], [h.title for h in hits], steps)

    def _score(self, g):
        cfg = self.cfg
        toks = g.tokens
        seq = math.exp(sum(lp for _, lp, _ in toks) / max(len(toks), 1)) if toks else 0.0
        rel = sup = use = 0.0
        if toks:
            a = toks[0][2]
            pr, pi = _p(a, SR_REL[0]), _p(a, SR_REL[1])
            rel = pr / (pr + pi) if pr + pi > 0 else 0.0
        for tok, _, a in toks:
            if tok in SR_SUP:
                ps = [_p(a, t) for t in SR_SUP]
                sup = (ps[0] + 0.5 * ps[1]) / sum(ps) if sum(ps) > 0 else 0.0
                break
        for tok, _, a in toks:
            if tok in SR_USE:
                ps = [_p(a, t) for t in SR_USE]
                use = sum(w * p for w, p in zip(SR_USE_W, ps)) / sum(ps) if sum(ps) > 0 else 0.0
                break
        final = seq + cfg["selfrag_w_rel"] * rel + cfg["selfrag_w_sup"] * sup + cfg["selfrag_w_use"] * use
        return {"seq": seq, "rel": rel, "sup": sup, "use": use, "final": final}


METHODS = {m.name: m for m in (NoR, OneR, IRCoT, FLARE, SelfRAG, GateRAG)}
