"""Ledger accounting, and the statistical properties the mock must have.

The mock tests are not testing "does the mock work" — they pin the specific
behaviours that make the four strategies differ from each other. If the mock
lost attractor errors, self-consistency would look invincible and every
downstream test would keep passing while measuring nothing.
"""

import pytest

from ttc.backends.base import GenRequest
from ttc.backends.mock import MockBackend
from ttc.dataset import extract_answer, load_gsm8k
from ttc.ledger import POLICY, VERIFIER, TokenLedger


@pytest.fixture(scope="module")
def problems():
    return load_gsm8k("data", n_train=40, n_val=10, n_test=10)["train"]


@pytest.fixture
def backend(problems):
    return MockBackend(problems, seed=7)


class TestLedger:
    def test_totals_add_up(self):
        led = TokenLedger()
        led.charge(POLICY, 100, 50)
        led.charge(VERIFIER, 200, 10, calls=4)
        assert (led.prompt_tokens, led.completion_tokens, led.total_tokens) == (300, 60, 360)
        assert led.calls == 5

    def test_stage_breakdown_separates_verifier_cost(self):
        led = TokenLedger()
        led.charge(POLICY, 100, 50)
        led.charge(VERIFIER, 200, 10)
        by = led.by_stage()
        assert by[POLICY]["total"] == 150 and by[VERIFIER]["total"] == 210

    def test_weighting_can_reprice(self):
        led = TokenLedger()
        led.charge(POLICY, 100, 50)
        assert led.weighted(1.0, 1.0) == 150
        assert led.weighted(0.1, 1.0) == pytest.approx(60.0)

    def test_since_isolates_one_problems_cost(self):
        led = TokenLedger()
        led.charge(POLICY, 10, 10)
        mark = len(led)
        led.charge(POLICY, 5, 5)
        assert led.since(mark).total_tokens == 10

    def test_rejects_negative(self):
        with pytest.raises(ValueError):
            TokenLedger().charge(POLICY, -1, 0)


class TestMockBackend:
    def test_is_deterministic(self, problems):
        a = MockBackend(problems, seed=7).generate([GenRequest(problems[0].question, 8)])
        b = MockBackend(problems, seed=7).generate([GenRequest(problems[0].question, 8)])
        assert [c.text for c in a[0]] == [c.text for c in b[0]]

    def test_seed_changes_draws(self, problems):
        a = MockBackend(problems, seed=1).generate([GenRequest(problems[0].question, 16)])
        b = MockBackend(problems, seed=2).generate([GenRequest(problems[0].question, 16)])
        assert [c.text for c in a[0]] != [c.text for c in b[0]]

    def test_returns_requested_shape(self, backend, problems):
        out = backend.generate([GenRequest(problems[0].question, 3), GenRequest(problems[1].question, 5)])
        assert [len(g) for g in out] == [3, 5]

    def test_charges_ledger_for_every_sample(self, backend, problems):
        backend.generate([GenRequest(problems[0].question, 10)])
        assert backend.ledger.calls == 10
        assert backend.ledger.total_tokens > 0

    def test_every_completion_has_extractable_answer(self, backend, problems):
        out = backend.generate([GenRequest(problems[0].question, 20)])
        assert all(extract_answer(c.text) is not None for c in out[0])

    def test_accuracy_is_in_a_useful_band(self, backend, problems):
        """The whole benchmark is uninformative if the mock is at 0% or 100%."""
        hits = 0
        for p in problems:
            out = backend.generate([GenRequest(p.question, 4)], temperature=0.8)
            hits += sum(extract_answer(c.text) == p.answer for c in out[0])
        acc = hits / (len(problems) * 4)
        assert 0.15 < acc < 0.80, f"mock accuracy {acc:.3f} outside a useful band"

    def test_difficulty_varies_across_problems(self, backend, problems):
        ds = [backend.difficulty(p) for p in problems]
        assert max(ds) - min(ds) > 0.4, "flat difficulty leaves adaptive allocation nothing to find"

    def test_wrong_answers_cluster(self, backend, problems):
        """Attractor errors: the key property that lets majority voting fail.

        If wrong answers were uniformly random, the modal wrong answer would
        almost never repeat and self-consistency would be unbeatable.
        """
        repeated = 0
        for p in problems:
            out = backend.generate([GenRequest(p.question, 24)], temperature=0.8)
            wrong = [a for c in out[0] if (a := extract_answer(c.text)) != p.answer]
            if wrong and max(wrong.count(w) for w in set(wrong)) >= 3:
                repeated += 1
        assert repeated >= len(problems) // 3, "wrong answers do not cluster into attractors"

    def test_logprobs_carry_correctness_signal(self, backend, problems):
        """A logprob verifier must beat random selection, without being an oracle."""
        right, wrong = [], []
        for p in problems:
            for c in backend.generate([GenRequest(p.question, 12)], temperature=0.8)[0]:
                (right if extract_answer(c.text) == p.answer else wrong).append(c.mean_logprob)
        assert sum(right) / len(right) > sum(wrong) / len(wrong)

    def test_good_prefix_helps_completion(self, backend, problems):
        """Tree search only pays off if committing to a good prefix raises p(correct)."""
        p = problems[0]
        plain = backend.generate([GenRequest(p.question, 32)], temperature=0.8)[0]
        seeded = backend.generate(
            [GenRequest(f"{p.question}\n[GOOD]\nStep 1: begin.", 32)], temperature=0.8
        )[0]
        acc_plain = sum(extract_answer(c.text) == p.answer for c in plain) / 32
        acc_seeded = sum(extract_answer(c.text) == p.answer for c in seeded) / 32
        assert acc_seeded > acc_plain


def test_mock_verifier_signal_is_useful_but_not_oracular(problems):
    """The mock's logprob must be a *fallible* verifier.

    The first end-to-end run failed this: per-token noise averaged out over ~30
    tokens, so mean logprob separated correct from incorrect almost perfectly
    and best-of-N sat on the oracle ceiling at every N. A mock that hands the
    verifier the answer cannot exercise any strategy that depends on the
    verifier being wrong sometimes.
    """
    from ttc.analysis import roc_auc

    backend = MockBackend(problems, seed=11)
    scores, labels = [], []
    for p in problems:
        for c in backend.generate([GenRequest(p.question, 16)], temperature=0.8)[0]:
            scores.append(c.mean_logprob)
            labels.append(int(extract_answer(c.text) == p.answer))
    auc = roc_auc(scores, labels)
    assert 0.58 < auc < 0.82, f"mock logprob AUC {auc:.3f} outside a realistic band"


class TestPoolCacheIsolation:
    """Regression tests for a bug that silently mixed splits into one cache file.

    The key originally covered model and sampling settings but not *which
    problems* were sampled, so a train run and a test run at identical settings
    resolved to the same path. The train run then 'resumed' the test file, found
    none of its own problems, and appended to it.
    """

    def test_key_depends_on_the_problem_set(self):
        from ttc.sampling import pool_path

        a = pool_path("hf:m", problem_ids=["test-1", "test-2"])
        b = pool_path("hf:m", problem_ids=["train-1", "train-2"])
        assert a != b

    def test_key_is_order_independent(self):
        from ttc.sampling import pool_path

        assert pool_path("hf:m", problem_ids=["a", "b"]) == pool_path("hf:m", problem_ids=["b", "a"])

    def test_key_still_separates_settings(self):
        from ttc.sampling import pool_path

        ids = ["test-1"]
        assert pool_path("hf:m", n=8, problem_ids=ids) != pool_path("hf:m", n=64, problem_ids=ids)

    def test_refuses_to_append_foreign_problems(self, problems, tmp_path):
        """Belt and braces: even a hand-made colliding file must be rejected."""
        import json

        from ttc.backends.base import GenRequest  # noqa: F401
        from ttc.sampling import build_pool

        backend = MockBackend(problems, seed=1)
        first, second = problems[:5], problems[5:10]
        build_pool(backend, list(first), n=2, cache_dir=tmp_path, progress=False)

        # Force a collision by writing the other split's problems into that file.
        path = next(tmp_path.glob("pool_*.jsonl"))
        with path.open("a") as fh:
            fh.write(json.dumps({"problem_id": second[0].id, "question": second[0].question,
                                 "gold": second[0].answer, "samples": []}) + "\n")
        with pytest.raises(RuntimeError, match="outside this run's set"):
            build_pool(backend, list(first), n=2, cache_dir=tmp_path, progress=False)

    def test_round_trips_scores_through_disk(self, problems, tmp_path):
        from ttc.sampling import build_pool, load_pool, save_pool

        backend = MockBackend(problems, seed=1)
        pools = build_pool(backend, list(problems[:4]), n=3, cache_dir=None, progress=False)
        pools[0].samples[0].scores["prm"] = 0.77
        pools[0].samples[0].score_tokens["prm"] = 300
        save_pool(pools, tmp_path / "p.jsonl")
        back = load_pool(tmp_path / "p.jsonl")
        assert back[0].samples[0].scores["prm"] == 0.77
        assert back[0].samples[0].score_tokens["prm"] == 300
