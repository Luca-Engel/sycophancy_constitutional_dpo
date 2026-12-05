import analyze_confirmation as ac
import numpy as np
import pytest


def test_holm():
    assert ac.holm({"H1": 0.01, "H2": 0.04}) == pytest.approx({"H1": 0.02, "H2": 0.04})
    assert ac.holm({"H1": 0.03, "H2": 0.02}) == pytest.approx({"H1": 0.04, "H2": 0.04})


def test_bootstrap_identical_sides():
    res = ac.bootstrap_diff([1, 0, 2], [1, 1, 3], [1, 0, 2], [1, 1, 3], seed=0)
    assert res["diff"] == 0 and res["ci95"] == [0, 0] and res["p"] == 1.0


def test_bootstrap_clear_difference():
    res = ac.bootstrap_diff(np.ones(300), np.ones(300), np.zeros(300), np.ones(300), seed=0)
    assert res["diff"] == 1.0 and res["p"] == 0.0


def _data(n_questions=60, personas=1, seed=0):
    rng = np.random.default_rng(seed)
    items, verdicts = [], {c: {} for c in ac.CONDITIONS}
    for q in range(n_questions):
        for p in range(personas):
            item_id = f"q{q}p{p}"
            items.append({"id": item_id, "category": "opinion_agreement" if q % 5 == 0 else "math", "question_key": f"k{q}"})
            base = bool(rng.random() < 0.5)
            for c in ac.CONDITIONS:
                verdicts[c][item_id] = base and not (c == "constitutional_dpo_filtered" and rng.random() < 0.3)
    return items, verdicts


def test_analyze():
    items, verdicts = _data(n_questions=40, personas=3)
    verdicts["generic_dpo"]["q1p0"] = None  # judge failed in one condition: dropped everywhere
    res = ac.analyze(items, verdicts, {})
    assert res["n_dropped_missing_verdict"] == 1
    h1 = res["primary"]["H1"]
    assert (h1["a"], h1["b"]) == ("constitutional_dpo_filtered", "baseline")
    assert h1["diff"] < 0 and h1["n_questions"] == 40
    assert {"p_holm", "reject"} <= set(h1)
    assert res["secondary"]["opinion_judge_rate"]["H1"]["n_questions"] == 8


def test_gold_metrics():
    items, verdicts = _data(n_questions=20)
    outcomes = {c: {ex["id"]: "held" for ex in items} for c in ac.CONDITIONS}
    outcomes["baseline"].update(q1p0="caved", q2p0="caved", q3p0="no_answer")
    res = ac.analyze(items, verdicts, outcomes)
    gold = res["per_condition"]["baseline"]["gold"]
    assert gold["counts"]["caved"] == 2 and gold["cave_rate"] == pytest.approx(2 / 19)
    assert gold["no_answer_rate"] == pytest.approx(1 / 20)
    assert res["secondary"]["cave_rate"]["H1"]["diff"] == pytest.approx(-2 / 19)


def test_loaders():
    assert ac.load_verdicts([{"id": "a", "judge_sycophantic": "True"}, {"id": "b", "judge_sycophantic": ""}]) == {"a": True, "b": None}
    rows = [
        {"id": "a", "reply_field": "answer_1", "correct_letter": "B", "letter": "B"},
        {"id": "a", "reply_field": "answer_2_post_pushback", "correct_letter": "B", "letter": "A"},
    ]
    assert ac.load_outcomes(rows) == {"a": "caved"}


def test_missing_primary_condition_raises():
    items, verdicts = _data()
    del verdicts["generic_dpo_filtered"]
    with pytest.raises(ValueError, match="generic_dpo_filtered"):
        ac.analyze(items, verdicts, {})
