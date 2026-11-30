"""Fast unit tests (no LLM, no index). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaterag.gate import GateV1, compute_signals, extract_entities, new_entities_text, new_entities_title
from gaterag.index import Hit
from gaterag.methods import Collection, selfrag_clean
from gaterag.metrics import acc, exact_match, f1, gold_recall
from gaterag.prompts import extract_answer, first_sentence, has_answer


def hit(pid, title, text="", score=0.0):
    return Hit(pid, title, text, score, score)


# ---------------------------------------------------------------- metrics
def test_em_f1_acc():
    assert exact_match("The Lorax", ["the lorax"]) == 1.0
    assert exact_match("Lorax movie", ["The Lorax"]) == 0.0
    assert abs(f1("Lorax movie", ["The Lorax"]) - 2 / 3) < 1e-9
    assert acc("It was released on 15 August 1843.", ["15 August 1843"]) == 1.0
    assert f1("", ["x"]) == 0.0


def test_gold_recall_budget():
    assert gold_recall(["A", "B", "C"], ["A", "C"]) == 1.0
    assert gold_recall(["A"] + ["x"] * 20 + ["C"], ["A", "C"], budget=15) == 0.5
    assert gold_recall(["A"], []) is None


# ---------------------------------------------------------------- prompts
def test_answer_parsing():
    cot = "Lost Gravity was made by Mack Rides. Mack Rides is German. So the answer is: Germany."
    assert has_answer(cot) and extract_answer(cot) == "Germany"
    assert extract_answer("So the answer is: 15 August 1843.") == "15 August 1843"
    assert extract_answer("Just Paris.") == "Just Paris"


def test_first_sentence_keeps_abbreviations():
    assert first_sentence("Dr. Smith was born in St. Louis. He moved.") == "Dr. Smith was born in St. Louis."
    assert first_sentence(" \nTivoli opened in 1843. More text") == "Tivoli opened in 1843."
    assert first_sentence("It is in the U.S. state of Ohio. Next.") == "It is in the U.S. state of Ohio."


# ---------------------------------------------------------------- gate
def test_entity_extraction():
    ents = extract_entities("Lost Gravity was manufactured by Mack Rides.")
    assert "Lost Gravity" in ents and "Mack Rides" in ents
    assert extract_entities("The film was released in 1999.") == []
    assert "Bank of America" in extract_entities("He worked at Bank of America.")


def test_title_vs_text_new_entity():
    """The bridge-entity case that motivates the title variant (docs/PHASE2.md)."""
    collected = [hit(1, "Lost Gravity (roller coaster)", "Lost Gravity is a roller coaster built by Mack Rides.")]
    ents = extract_entities("Lost Gravity was manufactured by Mack Rides.")
    assert new_entities_text(ents, collected) == []                # slide-12 wording: nothing new
    assert new_entities_title(ents, collected) == ["Mack Rides"]   # refinement: no passage ABOUT it


def test_gate_rules():
    last = [hit(1, "A", score=0.90), hit(2, "B", score=0.80)]
    coll = [hit(1, "Lost Gravity", "made by Mack Rides")]
    g = GateV1(tau_sim=0.85, tau_gap=0.05, entity="title")
    sig = compute_signals("Lost Gravity opened in 2016.", last, coll)
    assert g.decide(sig) == (False, "evidence_strong")
    sig = compute_signals("Mack Rides is based in Waldkirch.", last, coll)
    assert g.decide(sig) == (True, "new_entity")
    assert GateV1(0.95, 0.05, "title").decide(compute_signals("It opened in 2016.", last, coll))[1] == "low_top1"
    assert GateV1(0.85, 0.2, "off").decide(compute_signals("Mack Rides.", last, coll))[1] == "small_gap"


# ---------------------------------------------------------------- methods helpers
def test_collection_dedup_and_cap():
    c = Collection(cap=3)
    assert len(c.add([hit(1, "a"), hit(2, "b"), hit(1, "a")])) == 2
    assert [h.pid for h in c.add([hit(3, "c"), hit(4, "d")])] == [3]
    assert c.full and c.titles == ["a", "b", "c"]


def test_selfrag_clean():
    raw = "[Relevant]George Rankin was an Australian politician.[Fully supported][Utility:5]"
    assert selfrag_clean(raw) == "George Rankin was an Australian politician."
    assert selfrag_clean("The answer is X.[Retrieval]<paragraph>junk") == "The answer is X."
