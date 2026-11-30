"""Prompts shared by every method, so differences in results come from *retrieval
policy*, not prompt wording. Demonstrations are hand-written from well-known facts
and do not overlap with any evaluation question.
"""
from __future__ import annotations

import re

SYSTEM = (
    "You answer questions by reasoning step by step over the given Wikipedia paragraphs. "
    "After 'Reasoning:' write the chain of facts that leads to the answer, one short factual sentence "
    "per fact, each naming the entity it is about (for multi-hop questions: first find the bridge "
    "entity, then the fact about it). If the paragraphs do not contain a fact, use your own knowledge. "
    "Always finish with 'So the answer is: <answer>.' where <answer> is a short span (a name, place, "
    "date, number, or yes/no), never a full sentence. Do not answer before writing the reasoning."
)

DEMOS = [
    {
        "paragraphs": [
            ("Lost Gravity (roller coaster)",
             "Lost Gravity is a steel roller coaster at Walibi Holland in Biddinghuizen, Netherlands. "
             "It was manufactured by Mack Rides and opened in 2016."),
            ("Mack Rides",
             "Mack Rides GmbH & Co KG is a German company based in Waldkirch, Baden-Wurttemberg, "
             "that manufactures amusement rides and roller coasters."),
        ],
        "question": "In what country was Lost Gravity manufactured?",
        "cot": "Lost Gravity was manufactured by Mack Rides. Mack Rides is a company from Germany. "
               "So the answer is: Germany.",
    },
    {
        "paragraphs": [
            ("Nintendo", "Nintendo Co., Ltd. is a Japanese video game company founded on 23 September 1889 "
                         "by Fusajiro Yamauchi in Kyoto."),
            ("Sony", "Sony Group Corporation is a Japanese multinational conglomerate founded in 1946 "
                     "by Masaru Ibuka and Akio Morita."),
        ],
        "question": "Which company was founded first, Nintendo or Sony?",
        "cot": "Nintendo was founded in 1889. Sony was founded in 1946. 1889 is earlier than 1946. "
               "So the answer is: Nintendo.",
    },
    {
        "paragraphs": [
            ("Lost in Translation (film)", "Lost in Translation is a 2003 romantic comedy-drama film written "
                                           "and directed by Sofia Coppola."),
            ("Sofia Coppola", "Sofia Carmina Coppola (born May 14, 1971) is an American filmmaker. She is the "
                              "daughter of filmmakers Eleanor and Francis Ford Coppola."),
        ],
        "question": "Who is the father of the director of the film Lost in Translation?",
        "cot": "Lost in Translation was directed by Sofia Coppola. Sofia Coppola is the daughter of "
               "Francis Ford Coppola. So the answer is: Francis Ford Coppola.",
    },
]


def format_paragraphs(paras) -> str:
    """paras: iterable of (title, text) or objects with .title/.text"""
    out = []
    for p in paras:
        title, text = (p.title, p.text) if hasattr(p, "title") else p
        out.append(f"Wikipedia Title: {title}\n{text}")
    return "\n\n".join(out)


def _demo_block() -> str:
    blocks = []
    for d in DEMOS:
        blocks.append(f"{format_paragraphs(d['paragraphs'])}\n\nQuestion: {d['question']}\nReasoning: {d['cot']}")
    return "\n\n---\n\n".join(blocks)


DEMO_BLOCK = _demo_block()


def qa_user_message(question: str, paragraphs) -> str:
    ctx = format_paragraphs(paragraphs) if paragraphs else "(no paragraphs retrieved)"
    return (f"Examples:\n\n{DEMO_BLOCK}\n\n---\n\nNow answer the new question in the same format.\n\n"
            f"{ctx}\n\nQuestion: {question}")


# ----------------------------------------------------------- text utilities
_ABBR = r"(?<!\b[A-Z])(?<!\bMr)(?<!\bMrs)(?<!\bDr)(?<!\bSt)(?<!\bJr)(?<!\bSr)(?<!\bInc)(?<!\bCo)(?<!\bLtd)(?<!\bvs)(?<!\bNo)"
_SENT_END = re.compile(_ABBR + r"([.!?])(?=\s+[A-Z0-9\"'(]|\s*$)")


def first_sentence(text: str) -> str:
    text = text.strip().split("\n")[0].strip()
    m = _SENT_END.search(text)
    return text[: m.end()].strip() if m else text


def split_sentences(text: str) -> list[str]:
    out, rest = [], text.strip()
    while rest:
        s = first_sentence(rest)
        if not s:
            break
        out.append(s)
        rest = rest.strip()[len(s):].strip()
        if "\n" in text and not rest:
            break
    return out


_ANS = re.compile(r"answer is\s*:?\s*(.+)", re.I)


def has_answer(text: str) -> bool:
    return bool(_ANS.search(text))


def extract_answer(text: str) -> str:
    m = None
    for m in _ANS.finditer(text):
        pass
    if m is not None:
        ans = m.group(1).split("\n")[0].strip()
    else:
        sents = split_sentences(text)
        ans = sents[-1] if sents else text.strip()
    ans = ans.strip().strip('"').strip()
    return re.sub(r"[.\s]+$", "", ans)
