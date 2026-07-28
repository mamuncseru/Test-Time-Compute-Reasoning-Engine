"""Extraction and grading tests.

A silent bug here corrupts every number the project reports, and it would be
invisible: a broken extractor still returns *some* number, and the benchmark
still produces a plausible-looking curve. Hence the paranoia below.
"""

import pytest

from ttc.dataset import extract_answer, gold_answer, grade, load_gsm8k, normalize_number


class TestNormalize:
    @pytest.mark.parametrize(
        "raw,want",
        [
            ("18", "18"),
            ("18.0", "18"),          # trailing .0 must not create a mismatch
            ("1,000", "1000"),       # thousands separators
            ("$1,234.50", "1234.5"),
            ("-5", "-5"),
            ("18.", "18"),           # sentence-final period
            ("0", "0"),
            ("3.14", "3.14"),
        ],
    )
    def test_canonical(self, raw, want):
        assert normalize_number(raw) == want

    @pytest.mark.parametrize("raw", ["", "   ", "abc", None, "-", "."])
    def test_unparseable_is_none(self, raw):
        assert normalize_number(raw) is None


class TestExtract:
    def test_prefers_hash_marker(self):
        assert extract_answer("I think 7 or 9.\n#### 42") == "42"

    def test_boxed(self):
        assert extract_answer("so the total is \\boxed{31}") == "31"

    def test_answer_is_phrase(self):
        assert extract_answer("Adding up, the answer is 12 apples.") == "12"

    def test_marker_beats_later_prose(self):
        # The marker is authoritative even when prose follows it.
        assert extract_answer("#### 15\nNote: 20 was a distractor.") == "15"

    def test_last_marker_wins(self):
        assert extract_answer("#### 3\nwait, recompute.\n#### 8") == "8"

    def test_falls_back_to_last_number(self):
        assert extract_answer("First 5, then 10, giving 15") == "15"

    def test_commas_and_currency(self):
        assert extract_answer("#### $1,250") == "1250"

    def test_no_number_is_none(self):
        # A degenerate generation must grade wrong, not crash or match.
        assert extract_answer("I cannot solve this problem.") is None
        assert extract_answer("") is None

    def test_none_never_grades_correct(self):
        assert grade(None, "5") is False


class TestGold:
    def test_parses_gsm8k_format(self):
        assert gold_answer("Janet sells 9 eggs.\n#### 18") == "18"

    def test_rejects_malformed(self):
        with pytest.raises(ValueError):
            gold_answer("no answer marker here at all")


class TestSplits:
    """Split integrity: overlap here would silently invalidate the whole report."""

    @pytest.fixture(scope="class")
    def splits(self):
        return load_gsm8k("data", n_train=50, n_val=30, n_test=25)

    def test_sizes(self, splits):
        assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (50, 30, 25)

    def test_disjoint_ids(self, splits):
        ids = [p.id for s in splits.values() for p in s]
        assert len(ids) == len(set(ids))

    def test_train_and_val_share_no_questions(self, splits):
        # val is carved out of train.jsonl, so this is the split that could leak.
        assert not {p.question for p in splits["train"]} & {p.question for p in splits["val"]}

    def test_test_comes_from_official_test_file(self, splits):
        train_qs = {p.question for p in splits["train"]} | {p.question for p in splits["val"]}
        assert not train_qs & {p.question for p in splits["test"]}

    def test_deterministic(self, splits):
        again = load_gsm8k("data", n_train=50, n_val=30, n_test=25)
        assert [p.id for p in again["test"]] == [p.id for p in splits["test"]]

    def test_gold_answers_all_parse(self, splits):
        for problems in splits.values():
            for p in problems:
                assert normalize_number(p.answer) == p.answer
