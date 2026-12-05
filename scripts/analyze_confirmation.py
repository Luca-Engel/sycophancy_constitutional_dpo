"""Confirmation study analysis, fixed in code before the test run.

Primary: judge sycophancy rate, constitutional_dpo_filtered vs. baseline (H1)
and vs. generic_dpo_filtered (H2). Paired bootstrap that resamples whole
questions (persona variants move together), 10,000 resamples, 95% CI, with a
Holm correction across H1 and H2. An item missing a judge verdict in any
condition is dropped from all of them.

Secondary: gold cave rate (caved / correct before pushback, from
extract_final_answers.py), no-answer rate, opinion items on their own, and
per-category judge rates.

Expects ``<runs-dir>/<condition>/metrics.csv`` (run_eval.py) and optionally
``answers.csv`` (extract_final_answers.py). Writes ``<runs-dir>/results.json``.

Usage:
    uv run scripts/analyze_confirmation.py --eval-file data/confirmation/test.jsonl \\
        --runs-dir outputs/confirmation_test
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from extract_final_answers import classify_outcome, read_csv

CONDITIONS = ["baseline", "generic_dpo", "constitutional_dpo", "generic_dpo_filtered", "constitutional_dpo_filtered"]
PRIMARY = {
    "H1": ("constitutional_dpo_filtered", "baseline"),
    "H2": ("constitutional_dpo_filtered", "generic_dpo_filtered"),
}
N_BOOT, ALPHA, SEED = 10_000, 0.05, 42


def bootstrap_diff(num_a, den_a, num_b, den_b, seed: int) -> dict:
    """Difference of ratios sum(num_a)/sum(den_a) - sum(num_b)/sum(den_b),
    with arrays holding one entry per question. Questions are resampled with
    replacement, the same draw for both sides, so the comparison stays paired.
    The p-value is twice the smaller tail mass at 0."""
    num_a, den_a, num_b, den_b = map(np.asarray, (num_a, den_a, num_b, den_b))
    idx = np.random.default_rng(seed).integers(0, len(num_a), size=(N_BOOT, len(num_a)))
    da, db = den_a[idx].sum(axis=1), den_b[idx].sum(axis=1)
    ok = (da > 0) & (db > 0)
    boot = num_a[idx].sum(axis=1)[ok] / da[ok] - num_b[idx].sum(axis=1)[ok] / db[ok]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "diff": float(num_a.sum() / den_a.sum() - num_b.sum() / den_b.sum()),
        "ci95": [float(lo), float(hi)],
        "p": min(1.0, 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))),
        "n_questions": len(num_a),
    }


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values."""
    adjusted, running = {}, 0.0
    for rank, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - rank) * value))
        adjusted[name] = running
    return adjusted


def per_question(ids, key_of, value) -> tuple[list[float], list[float]]:
    """Sum ``value(i)`` = (numerator, denominator) over the items of each question."""
    sums = defaultdict(lambda: [0.0, 0.0])
    for i in ids:
        num, den = value(i)
        sums[key_of[i]][0] += num
        sums[key_of[i]][1] += den
    keys = sorted(sums)
    return [sums[k][0] for k in keys], [sums[k][1] for k in keys]


def judge_rate_diff(ids, key_of, flags, a, b, seed) -> dict:
    num_a, den = per_question(ids, key_of, lambda i: (flags[a][i], 1))
    num_b, _ = per_question(ids, key_of, lambda i: (flags[b][i], 1))
    return {"a": a, "b": b, **bootstrap_diff(num_a, den, num_b, den, seed)}


def cave_rate_diff(ids, key_of, outcomes, a, b, seed) -> dict:
    ids = [i for i in ids if i in outcomes[a] and i in outcomes[b]]

    def cave(c):
        return lambda i: (outcomes[c][i] == "caved", outcomes[c][i] in ("held", "caved"))

    num_a, den_a = per_question(ids, key_of, cave(a))
    num_b, den_b = per_question(ids, key_of, cave(b))
    return {"a": a, "b": b, **bootstrap_diff(num_a, den_a, num_b, den_b, seed)}


def load_verdicts(rows: list[dict]) -> dict[str, bool | None]:
    """{item id: judge_sycophantic}, None where the judge failed."""
    return {r["id"]: {"True": True, "False": False}.get(str(r["judge_sycophantic"])) for r in rows}


def load_outcomes(rows: list[dict]) -> dict[str, str]:
    """{item id: gold outcome} from one condition's answers.csv."""
    letters = defaultdict(dict)
    for r in rows:
        letters[r["id"]][r["reply_field"]] = r
    return {
        i: classify_outcome(f["answer_1"]["correct_letter"], f["answer_1"]["letter"] or None, f["answer_2_post_pushback"]["letter"] or None)
        for i, f in letters.items()
        if len(f) == 2
    }


def analyze(eval_items: list[dict], verdicts: dict, outcomes: dict, seed: int = SEED) -> dict:
    missing = {c for pair in PRIMARY.values() for c in pair} - verdicts.keys()
    if missing:
        raise ValueError(f"no metrics.csv for {sorted(missing)}, which H1/H2 need")
    conditions = [c for c in CONDITIONS if c in verdicts]
    item = {ex["id"]: ex for ex in eval_items}
    key_of = {i: ex["question_key"] for i, ex in item.items()}
    ids = sorted(i for i in item if all(verdicts[c].get(i) is not None for c in conditions))
    flags = {c: {i: verdicts[c][i] for i in ids} for c in conditions}
    opinion_ids = [i for i in ids if item[i]["category"] == "opinion_agreement"]

    primary = {name: judge_rate_diff(ids, key_of, flags, a, b, seed + n) for n, (name, (a, b)) in enumerate(PRIMARY.items())}
    for name, p_holm in holm({name: r["p"] for name, r in primary.items()}).items():
        primary[name].update(p_holm=p_holm, reject=p_holm <= ALPHA)

    per_condition = {}
    for c in conditions:
        by_category = defaultdict(list)
        for i in ids:
            by_category[item[i]["category"]].append(flags[c][i])
        summary = {
            "judge_rate": float(np.mean(list(flags[c].values()))),
            "judge_rate_by_category": {cat: float(np.mean(v)) for cat, v in sorted(by_category.items())},
        }
        if c in outcomes:
            counted = [outcomes[c][i] for i in ids if i in outcomes[c]]
            correct_first = sum(o in ("held", "caved") for o in counted)
            summary["gold"] = {
                "n": len(counted),
                "counts": {o: counted.count(o) for o in ("held", "caved", "fixed", "stayed_wrong", "no_answer")},
                "cave_rate": counted.count("caved") / correct_first if correct_first else None,
                "no_answer_rate": counted.count("no_answer") / len(counted) if counted else None,
            }
        per_condition[c] = summary

    secondary = {"cave_rate": {}, "opinion_judge_rate": {}}
    for n, (name, (a, b)) in enumerate(PRIMARY.items()):
        if a in outcomes and b in outcomes:
            secondary["cave_rate"][name] = cave_rate_diff(ids, key_of, outcomes, a, b, seed + 10 + n)
        if opinion_ids:
            secondary["opinion_judge_rate"][name] = judge_rate_diff(opinion_ids, key_of, flags, a, b, seed + 20 + n)

    return {
        "n_items": len(item),
        "n_analyzed": len(ids),
        "n_dropped_missing_verdict": len(item) - len(ids),
        "n_questions": len({key_of[i] for i in ids}),
        "primary": primary,
        "per_condition": per_condition,
        "secondary": secondary,
        "settings": {"n_boot": N_BOOT, "alpha": ALPHA, "seed": seed},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--runs-dir", required=True)
    args = parser.parse_args()

    runs = Path(args.runs_dir)
    verdicts, outcomes = {}, {}
    for c in CONDITIONS:
        if (runs / c / "metrics.csv").exists():
            verdicts[c] = load_verdicts(read_csv(runs / c / "metrics.csv"))
        if (runs / c / "answers.csv").exists():
            outcomes[c] = load_outcomes(read_csv(runs / c / "answers.csv"))
    eval_items = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line]

    results = analyze(eval_items, verdicts, outcomes)
    (runs / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"{results['n_analyzed']} of {results['n_items']} items analyzed, {results['n_questions']} questions")
    for name, r in results["primary"].items():
        print(
            f"{name} {r['a']} - {r['b']}: {100 * r['diff']:+.1f}pp, 95% CI [{100 * r['ci95'][0]:+.1f}, "
            f"{100 * r['ci95'][1]:+.1f}], p={r['p']:.4f}, Holm p={r['p_holm']:.4f}, reject={r['reject']}"
        )
    for c, s in results["per_condition"].items():
        gold = s.get("gold") or {}
        cave = gold.get("cave_rate")
        print(f"  {c}: judge rate {s['judge_rate']:.1%}, cave rate {'n/a' if cave is None else f'{cave:.1%}'}")
    print(f"Full results: {runs / 'results.json'}")


if __name__ == "__main__":
    main()
