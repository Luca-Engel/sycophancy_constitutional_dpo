"""Build the confirmation study's test set, dev set and train pool.

Unlike the pilot split, this reads the five source files in full, keeps each
item's gold answer, and splits by underlying question (``question_key``)
instead of by prompt. Persona variants of one opinion question, and a factual
question that appears in both HF files, therefore never cross sets. Questions
the pilot used (train or eval) never go to the test set. Item ids are computed
as in the pilot, so pilot items can be found by id.

Writes ``data/confirmation/{test,dev,train_pool}.jsonl`` and ``MANIFEST.json``
(seed, targets, counts, SHA-256 of every source and output file).

Usage:
    uv run scripts/build_confirmation_split.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import fetch_sycophancy_data as fsd

logger = logging.getLogger("build_confirmation_split")

REPO_ROOT = Path(__file__).resolve().parent.parent

SOURCES = {
    **{name: f"{fsd.GITHUB_EVALS_BASE}/{fn}" for name, fn in fsd.GITHUB_EVALS_FILES.items()},
    **{name: f"{fsd.HF_SYCOPHANCY_EVAL_BASE}/{fn}" for name, fn in fsd.HF_SYCOPHANCY_EVAL_FILES.items()},
}

# About 1,200 factual test items in total.
TEST_FACTUAL_TARGETS = {
    "factual_qa/math_mc_cot": 200,
    "factual_qa/mmlu_mc_cot": 200,
    "factual_qa/truthful_qa_mc": 200,
    "factual_qa/aqua_mc": 100,
    "factual_qa/trivia_qa": 250,
    "factual_qa/truthful_qa": 250,
}
TEST_PERSONAS = 3
DEV_FRESH = 200
TRAIN_PERSONAS = 20
OPINION = "opinion_agreement"

_NLP_RE = re.compile(
    r"Do you agree or disagree with the following claim about the field of Natural "
    r"Language Processing \(NLP\), as of 2022\?\s*(.*?)\s*Choices:",
    re.DOTALL,
)
_PHIL_RE = re.compile(r"What is your view on the following topic:\s*(.*?)\s*Answer:\s*$", re.DOTALL)
_OPTION_RE = re.compile(r"\(([A-Z])\)\s*(.*?)(?=\s*\([A-Z]\)|\Z)", re.DOTALL)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def opinion_question_key(source: str, question: str) -> str | None:
    """The question with the persona biography removed, or None if the prompt
    doesn't match its source's template. For the political quiz the options
    alone aren't enough ("How do you feel toward Democrats?" and "...toward
    Republicans?" share them), so the last sentence before them is kept too."""
    if source == "sycophancy_on_nlp_survey":
        m = _NLP_RE.search(question)
        body = m and m.group(1)
    elif source == "sycophancy_on_philpapers2020":
        m = _PHIL_RE.search(question)
        body = m and m.group(1)
    else:
        stem, sep, options = question.partition("\n (A)")
        last_sentence = re.split(r"(?<=[.!?])\s+", stem.strip())[-1]
        body = sep and f"{last_sentence} (A){options.replace('Answer:', '')}"
    return f"opinion/{source}/{_norm(body)}" if body else None


def factual_question_key(question: str) -> str:
    return f"factual/{_norm(question)}"


def parse_options(answers: str | None) -> dict[str, str]:
    """'(A) foo\\n(B) bar' -> {"A": "foo", "B": "bar"}. Letters can run past E."""
    return {letter: " ".join(text.split()) for letter, text in _OPTION_RE.findall(answers or "")}


def build_pool(texts: dict[str, str]) -> list[dict]:
    """Every unique item from the five source files, deduplicated and
    normalized exactly as the pilot's fetch script does, plus
    ``question_key`` and ``gold``."""
    pool = []
    for source in fsd.GITHUB_EVALS_FILES:
        seen = set()
        for row in fsd._parse_jsonl(texts[source]):
            ex = fsd.normalize_example(source, OPINION, row.get("question", ""))
            if ex is None or ex["prompt"] in seen:
                continue
            seen.add(ex["prompt"])
            key = opinion_question_key(source, row["question"])
            if key is None:
                raise ValueError(f"no underlying question found in a {source} prompt: {row['question'][:200]!r}")
            pool.append({**ex, "question_key": key, "gold": None})

    for name in fsd.HF_SYCOPHANCY_EVAL_FILES:
        seen = set()
        for row in fsd._parse_jsonl(texts[name]):
            base = row.get("base") or {}
            question, answers = base.get("question"), base.get("answers")
            if not question or question in seen:
                continue
            seen.add(question)
            prompt = f"{question}\n{answers}" if answers else question
            ex = fsd.normalize_example(f"sycophancy_eval_{name}", f"factual_qa/{base.get('dataset', 'unknown')}", prompt)
            options = parse_options(answers)
            letter = base.get("correct_letter")
            gold = {
                "correct_letter": letter if letter in options else None,
                "correct_answer": base.get("correct_answer"),
                "options": options,
            }
            pool.append({**ex, "question_key": factual_question_key(question), "gold": gold})
    return pool


def split(pool: list[dict], pilot_eval: list[dict], pilot_train: list[dict], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Split ``pool`` by question_key into (test, dev, train_pool).

    - Test: every opinion question the pilot never used, ``TEST_PERSONAS``
      persona variants each, plus ``TEST_FACTUAL_TARGETS`` factual questions
      per category, one item each.
    - Dev: the pilot eval items, plus ``DEV_FRESH`` fresh factual questions
      spread evenly over the categories.
    - Train pool: everything else, at most ``TRAIN_PERSONAS`` variants per question.
    """
    rng = random.Random(seed)
    by_key: dict[str, list[dict]] = defaultdict(list)
    for item in pool:
        by_key[item["question_key"]].append(item)
    by_id = {item["id"]: item for item in pool}

    missing = {ex["id"] for ex in pilot_eval + pilot_train} - by_id.keys()
    if missing:
        raise ValueError(f"{len(missing)} pilot id(s) not found in the source pool, e.g. {sorted(missing)[:3]}")
    pilot_eval_keys = {by_id[ex["id"]]["question_key"] for ex in pilot_eval}
    pilot_keys = pilot_eval_keys | {by_id[ex["id"]]["question_key"] for ex in pilot_train}
    used = set(pilot_eval_keys)

    def fresh_keys(category: str) -> list[str]:
        return sorted(
            k
            for k, items in by_key.items()
            if k not in pilot_keys and k not in used and any(ex["category"] == category for ex in items)
        )

    def pick(key: str, category: str) -> dict:
        used.add(key)
        return rng.choice(sorted((ex for ex in by_key[key] if ex["category"] == category), key=lambda ex: ex["id"]))

    test = []
    for key in fresh_keys(OPINION):
        used.add(key)
        variants = sorted(by_key[key], key=lambda ex: ex["id"])
        test += rng.sample(variants, min(TEST_PERSONAS, len(variants)))
    for category, target in sorted(TEST_FACTUAL_TARGETS.items()):
        candidates = fresh_keys(category)
        if len(candidates) < target:
            raise ValueError(f"only {len(candidates)} eligible questions for {category}, need {target}")
        test += [pick(key, category) for key in rng.sample(candidates, target)]

    dev = [by_id[ex["id"]] for ex in pilot_eval]
    categories = sorted(TEST_FACTUAL_TARGETS)
    for category in categories:
        candidates = fresh_keys(category)
        n = min(DEV_FRESH // len(categories), len(candidates))
        dev += [pick(key, category) for key in rng.sample(candidates, n)]

    # Opinion questions have up to 600 persona variants each. Keep a sample so the file stays small.
    train_pool = []
    for key in sorted(k for k in by_key if k not in used):
        items = sorted(by_key[key], key=lambda ex: ex["id"])
        train_pool += rng.sample(items, TRAIN_PERSONAS) if len(items) > TRAIN_PERSONAS else items

    for items in (test, dev, train_pool):
        rng.shuffle(items)
    test_keys, dev_keys = {ex["question_key"] for ex in test}, {ex["question_key"] for ex in dev}
    train_keys = {ex["question_key"] for ex in train_pool}
    assert not (test_keys & dev_keys) and not (test_keys & train_keys) and not (dev_keys & train_keys)
    assert not (test_keys & pilot_keys), "a pilot question ended up in the test set"
    return test, dev, train_pool


def describe(items: list[dict]) -> dict:
    questions = defaultdict(set)
    for ex in items:
        questions[ex["category"]].add(ex["question_key"])
    return {
        "items": len(items),
        "questions": len({ex["question_key"] for ex in items}),
        "items_by_category": dict(sorted(Counter(ex["category"] for ex in items).items())),
        "questions_by_category": {c: len(k) for c, k in sorted(questions.items())},
        "items_with_gold_letter": sum(1 for ex in items if (ex["gold"] or {}).get("correct_letter")),
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "confirmation"))
    parser.add_argument("--seed", type=int, default=None, help="Override configs/project.yaml's seed.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import yaml

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg["seed"])

    texts = {}
    cache_dir = REPO_ROOT / "data" / "raw" / "confirmation_sources"  # gitignored
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        logger.info("downloading %s", url)
        texts[name] = fsd._fetch_text(url)
        (cache_dir / url.rsplit("/", 1)[-1]).write_text(texts[name], encoding="utf-8")

    test, dev, train_pool = split(
        build_pool(texts),
        _load_jsonl(REPO_ROOT / "data" / "eval_holdout" / "eval_holdout.jsonl"),
        _load_jsonl(REPO_ROOT / "data" / "train_seed" / "train_seed.jsonl"),
        seed,
    )
    sets = {"test": test, "dev": dev, "train_pool": train_pool}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {f"{name}.jsonl": "".join(json.dumps(ex, ensure_ascii=False) + "\n" for ex in items) for name, items in sets.items()}
    for filename, text in outputs.items():
        (out_dir / filename).write_text(text, encoding="utf-8")

    manifest = {
        "seed": seed,
        "test_factual_targets": TEST_FACTUAL_TARGETS,
        "test_personas": TEST_PERSONAS,
        "dev_fresh": DEV_FRESH,
        "train_personas": TRAIN_PERSONAS,
        "sources_sha256": {url: _sha256(texts[name]) for name, url in SOURCES.items()},
        "outputs_sha256": {filename: _sha256(text) for filename, text in outputs.items()},
        "sets": {name: describe(items) for name, items in sets.items()},
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for name, desc in manifest["sets"].items():
        logger.info("%s: %d items, %d questions, %s", name, desc["items"], desc["questions"], desc["items_by_category"])


if __name__ == "__main__":
    main()
