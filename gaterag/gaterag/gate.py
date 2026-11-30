"""Database-aware retrieval gate (Phase 2, slide 12).

Before every *follow-up* search in the IRCoT loop the gate looks at cheap signals
and decides SEARCH or SKIP. No training is involved in v1.

Signals (all logged at every step, so Phase 3 can train Gate v2 on them):
  top1        top-1 similarity score of the last search        (slide 12)
  gap         top1 - top2 of the last search                    (slide 12)
  new_ent_text  sentence names an entity absent from the text of
                all collected passages                          (slide 12 wording)
  new_ent_title sentence names an entity that has no collected passage
                *about it* (title match)                         (Phase 2 refinement)
  coverage    max cosine(sentence, collected passages) -- uses the
              cached embeddings, so it costs no database search  (logged for v2)

Why the title variant: in a bridge question the CoT sentence "Lost Gravity was
manufactured by Mack Rides" names the bridge entity *Mack Rides*. That string is
already inside the Lost Gravity passage, so the text check says "nothing new"
and the gate would wrongly skip the hop-2 search. The title check asks the
question we actually care about -- do we have a passage *about* Mack Rides?

Rule (Gate v1):
  SKIP  iff  top1 >= tau_sim  and  gap >= tau_gap  and  not new_entity
  SEARCH otherwise.
"""
from __future__ import annotations

import re

import numpy as np

_STOP_CAPS = {
    "The", "A", "An", "This", "That", "These", "Those", "He", "She", "It", "They", "His", "Her", "Its",
    "Their", "There", "So", "Then", "Both", "In", "On", "At", "By", "For", "From", "Of", "And", "But", "Or",
    "As", "After", "Before", "During", "While", "When", "Where", "Which", "Who", "What", "Since", "However",
    "Therefore", "Thus", "Also", "Yes", "No", "Answer", "Question", "Wikipedia", "Title", "We", "I", "One",
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December",
}
_CONNECT = {"of", "the", "de", "von", "van", "la", "le", "du", "and", "&", "der", "da", "di", "y"}
_TOKEN = re.compile(r"[\w'&.-]+|\"[^\"]+\"")


def _norm(s: str) -> str:
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def extract_entities(sentence: str) -> list[str]:
    """Heuristic named-entity spans: runs of Capitalised words (allowing short
    connectors like 'of'/'de'), quoted strings, and 4-digit years are ignored
    (years are attributes, not things you search for)."""
    sentence = sentence.replace("So the answer is", "")
    ents = [m[1:-1] for m in re.findall(r"\"[^\"]{2,60}\"", sentence)]
    words = [w.strip(".,;:!?'\"()") for w in re.sub(r"\"[^\"]*\"", " ", sentence).split()]
    cur = []
    for i, w in enumerate(words):
        if w and w[0].isupper() and not (not cur and w in _STOP_CAPS):
            cur.append(w)
        elif cur and w.lower() in _CONNECT and i + 1 < len(words) and words[i + 1][:1].isupper():
            cur.append(w)
        else:
            if cur:
                ents.append(" ".join(cur))
            cur = []
    if cur:
        ents.append(" ".join(cur))
    out = []
    for e in ents:
        e = e.strip()
        if len(e) >= 2 and e not in _STOP_CAPS and _norm(e) and e not in out:
            out.append(e)
    return out


def new_entities_text(entities, passages) -> list[str]:
    blob = _norm(" ".join(f"{p.title} {p.text}" for p in passages))
    return [e for e in entities if _norm(e) not in blob]


def new_entities_title(entities, passages) -> list[str]:
    titles = [_norm(p.title) for p in passages]
    out = []
    for e in entities:
        ne = _norm(e)
        if not any(ne == t or ne in t or (t and t in ne) for t in titles):
            out.append(e)
    return out


def compute_signals(sentence, last_hits, collected, retriever=None, sent_vec=None) -> dict:
    scores = [h.dense_score for h in last_hits if h.dense_score == h.dense_score]  # drop NaN
    top1 = scores[0] if scores else 0.0
    gap = (scores[0] - scores[1]) if len(scores) > 1 else 0.0
    ents = extract_entities(sentence)
    sig = {
        "top1": float(top1), "gap": float(gap), "entities": ents,
        "new_ent_text": new_entities_text(ents, collected),
        "new_ent_title": new_entities_title(ents, collected),
        "coverage": None,
    }
    if retriever is not None and sent_vec is not None and collected:
        pids = [p.pid for p in collected]
        sig["coverage"] = float(np.max(retriever.emb[pids] @ sent_vec))
    return sig


class GateV1:
    def __init__(self, tau_sim: float, tau_gap: float, entity: str = "title"):
        assert entity in ("text", "title", "off")
        self.tau_sim, self.tau_gap, self.entity = tau_sim, tau_gap, entity

    def decide(self, sig: dict) -> tuple[bool, str]:
        """Returns (search?, reason)."""
        if self.entity == "text" and sig["new_ent_text"]:
            return True, "new_entity"
        if self.entity == "title" and sig["new_ent_title"]:
            return True, "new_entity"
        if sig["top1"] < self.tau_sim:
            return True, "low_top1"
        if sig["gap"] < self.tau_gap:
            return True, "small_gap"
        return False, "evidence_strong"

    def describe(self):
        return f"gate(tau_sim={self.tau_sim},tau_gap={self.tau_gap},entity={self.entity})"
