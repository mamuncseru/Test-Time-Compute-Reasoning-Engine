"""GSM8K loading, deterministic splits, answer extraction, and grading.

Grading is exact match on a normalised number. There is no LLM judge anywhere
in the scoring loop — a judge would make the accuracy axis depend on a model,
and the whole point of the benchmark is to vary model compute and watch
accuracy move. The scorer must not move with it.

Extraction is the one place a silent bug would corrupt every result in the
project, so it is deliberately conservative and covered by tests: it prefers
explicitly marked answers and only falls back to "last number in the text"
when nothing is marked.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

# --- answer extraction -------------------------------------------------------

_NUMBER = r"-?\$?\d[\d,]*\.?\d*"
# Ordered by trustworthiness: an explicit marker beats a bare trailing number.
_MARKERS = [
    re.compile(r"####\s*(" + _NUMBER + r")"),
    re.compile(r"\\boxed\{\s*\$?(" + _NUMBER + r")\s*\}"),
    re.compile(r"(?:final answer|the answer)\s*(?:is|:)\s*\**\s*(" + _NUMBER + r")", re.I),
]
_ANY_NUMBER = re.compile(_NUMBER)


def normalize_number(raw: str | None) -> str | None:
    """Canonicalise a numeric string so 1,000 / $1000 / 1000.0 all compare equal."""
    if raw is None:
        return None
    s = raw.strip().replace(",", "").replace("$", "").rstrip(".")
    if not s or s in {"-", "."}:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v != v or v in (float("inf"), float("-inf")):  # NaN / inf
        return None
    # Integers render without a decimal point so "18" == "18.0" == "18.00".
    return str(int(v)) if v == int(v) else f"{v:g}"


def extract_answer(text: str) -> str | None:
    """Pull the final numeric answer out of a model completion.

    Returns None when the completion contains no number at all — which is a real
    outcome (a truncated or degenerate generation) and must be graded wrong
    rather than crashing or silently matching.
    """
    if not text:
        return None
    for pattern in _MARKERS:
        found = pattern.findall(text)
        if found:
            value = normalize_number(found[-1])
            if value is not None:
                return value
    found = _ANY_NUMBER.findall(text)
    for candidate in reversed(found):  # last number that actually parses
        value = normalize_number(candidate)
        if value is not None:
            return value
    return None


def gold_answer(gsm8k_answer: str) -> str:
    """The reference answer from a GSM8K solution, which always ends '#### N'."""
    value = normalize_number(gsm8k_answer.rsplit("####", 1)[-1])
    if value is None:
        raise ValueError(f"unparseable gold answer: {gsm8k_answer[-80:]!r}")
    return value


def grade(prediction: str | None, gold: str) -> bool:
    return prediction is not None and prediction == gold


# --- problems and splits -----------------------------------------------------


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    answer: str  # normalised gold number
    solution: str  # gold chain of thought, used for few-shot prompts only
    split: str

    def to_dict(self) -> dict:
        return {"id": self.id, "question": self.question, "answer": self.answer, "split": self.split}


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_gsm8k(
    data_dir: str | Path = "data",
    *,
    n_train: int = 500,
    n_val: int = 300,
    n_test: int = 250,
    seed: int = 0,
) -> dict[str, list[Problem]]:
    """Load GSM8K and cut three disjoint splits.

    GSM8K ships only train and test. `val` is carved out of the *train* file so
    the official test set is never used for tuning — val and train come from
    disjoint halves of train.jsonl, and test is a deterministic subsample of the
    official 1319-problem test set.

    Subsampling test is a budget decision, not a methodological one: the sample
    is drawn once with a fixed seed and every strategy sees the identical set,
    so comparisons between strategies are paired.
    """
    data_dir = Path(data_dir)
    train_rows = _read_jsonl(data_dir / "gsm8k_train.jsonl")
    test_rows = _read_jsonl(data_dir / "gsm8k_test.jsonl")

    rng = random.Random(seed)
    train_idx = list(range(len(train_rows)))
    rng.shuffle(train_idx)
    if n_train + n_val > len(train_idx):
        raise ValueError(f"asked for {n_train + n_val} train+val, only {len(train_idx)} available")
    take_train = sorted(train_idx[:n_train])
    take_val = sorted(train_idx[n_train : n_train + n_val])

    test_idx = list(range(len(test_rows)))
    rng.shuffle(test_idx)
    take_test = sorted(test_idx[: min(n_test, len(test_idx))])

    def build(rows: list[dict], picks: list[int], split: str) -> list[Problem]:
        return [
            Problem(
                id=f"{split}-{i:05d}",
                question=rows[i]["question"].strip(),
                answer=gold_answer(rows[i]["answer"]),
                solution=rows[i]["answer"].strip(),
                split=split,
            )
            for i in picks
        ]

    return {
        "train": build(train_rows, take_train, "train"),
        "val": build(train_rows, take_val, "val"),
        "test": build(test_rows, take_test, "test"),
    }
