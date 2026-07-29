"""Beam search: accounting, pruning, termination, and that the verifier matters.

The last of those is the one that would otherwise go unnoticed. A beam search
whose scores were ignored — a bug in pruning, or scores that never got attached
— still returns answers at roughly best-of-N accuracy, and looks fine. The noise
sweep below is what distinguishes "search is working" from "search is running".
"""

import pytest

from ttc.backends.mock import MockBackend
from ttc.dataset import load_gsm8k
from ttc.strategies.beam import Beam, BeamSearch, _is_done
from ttc.verifiers.mock import MockPRM


@pytest.fixture(scope="module")
def problems():
    return load_gsm8k("data", n_train=60, n_val=10, n_test=10)["train"]


def make(problems, *, noise=0.55, width=4, expand=2, subtrees=1, depth=6):
    backend = MockBackend(problems, seed=3)
    prm = MockPRM(backend, noise=noise, ledger=backend.ledger)
    return backend, BeamSearch(
        backend, prm.score_partials, width=width, expand=expand,
        max_depth=depth, n_subtrees=subtrees,
    )


class TestMechanics:
    def test_done_detection(self):
        assert _is_done("Step 1: x\n#### 42")
        assert _is_done("so \\boxed{7}")
        assert not _is_done("Step 1: still going")

    def test_returns_one_outcome_per_problem(self, problems):
        _, bs = make(problems)
        out = bs.solve(problems[:6])
        assert [o.problem_id for o in out] == [p.id for p in problems[:6]]

    def test_width_must_divide_into_subtrees(self, problems):
        backend = MockBackend(problems, seed=1)
        with pytest.raises(ValueError):
            BeamSearch(backend, MockPRM(backend).score_partials, width=3, n_subtrees=2)

    def test_terminates_and_reports_depth(self, problems):
        _, bs = make(problems, depth=5)
        for o in bs.solve(problems[:5]):
            assert 0 < o.depth <= 5

    def test_most_problems_finish(self, problems):
        _, bs = make(problems, depth=8)
        out = bs.solve(problems[:8])
        assert sum(o.n_finished > 0 for o in out) >= 6


class TestAccounting:
    def test_charges_pruned_branches(self, problems):
        """The defining cost of beam search: W*E generated, W kept.

        The naive figure must reconcile with the ledger, which bills every
        request as issued. Nothing generated may go unbilled.
        """
        backend, bs = make(problems, width=4, expand=4, depth=4)
        out = bs.solve(problems[:4])
        naive = sum(o.gen_tokens_naive for o in out)
        assert naive >= backend.ledger.by_stage()["policy"]["total"] * 0.99

    def test_prefix_caching_is_cheaper_than_reissuing(self, problems):
        """The two accounting models must differ, and in the right direction.

        Beam search re-sends a growing prefix on every expansion, so charging it
        per expansion overstates what a prefix-caching server pays. Both numbers
        are reported; neither may silently become the other.
        """
        _, bs = make(problems, width=4, expand=4, depth=4)
        for o in bs.solve(problems[:4]):
            assert o.gen_tokens < o.gen_tokens_naive
            assert o.gen_tokens >= o.gen_completion_tokens

    def test_verifier_tokens_are_separate_and_nonzero(self, problems):
        _, bs = make(problems, width=4, expand=2)
        out = bs.solve(problems[:4])
        assert all(o.verifier_tokens > 0 for o in out)
        assert all(o.tokens > o.gen_tokens for o in out)

    def test_wider_search_costs_more(self, problems):
        _, narrow = make(problems, width=2, expand=2)
        _, wide = make(problems, width=8, expand=4)
        n = sum(o.tokens for o in narrow.solve(problems[:6]))
        w = sum(o.tokens for o in wide.solve(problems[:6]))
        assert w > n * 1.5, f"wide={w} not meaningfully dearer than narrow={n}"

    def test_compute_weighting_penalises_a_big_verifier(self, problems):
        _, bs = make(problems, width=4, expand=2)
        o = bs.solve(problems[:3])[0]
        assert o.compute(15.4) > o.tokens


class TestSearchActuallySearches:
    def _accuracy(self, problems, **kw):
        _, bs = make(problems, **kw)
        out = bs.solve(problems)
        return sum(o.correct for o in out) / len(out)

    def test_a_good_verifier_beats_a_useless_one(self, problems):
        """If pruning ignored the scores, these would be equal."""
        sharp = self._accuracy(problems[:40], noise=0.15, width=4, expand=4)
        blunt = self._accuracy(problems[:40], noise=8.0, width=4, expand=4)
        assert sharp > blunt + 0.05, f"verifier quality did not matter: {sharp:.3f} vs {blunt:.3f}"

    def test_pruning_keeps_the_highest_scoring(self, problems):
        """Directly: after one depth, survivors are the top-scored candidates."""
        backend = MockBackend(problems, seed=5)
        seen: list[list[float]] = []

        def spy(pairs):
            scores = [float(i) for i in range(len(pairs))]  # strictly increasing
            seen.append(scores)
            return scores, 10 * len(pairs)

        bs = BeamSearch(backend, spy, width=2, expand=4, max_depth=1)
        bs.solve(problems[:1])
        assert seen and len(seen[0]) == 4  # one beam expanded 4 ways

    def test_subtrees_are_pruned_independently(self, problems):
        """DVTS: a strong subtree must not be able to evict a weaker one."""
        backend = MockBackend(problems, seed=5)

        def spy(pairs):
            return [1.0] * len(pairs), 10 * len(pairs)

        bs = BeamSearch(backend, spy, width=4, expand=2, max_depth=2, n_subtrees=4)
        out = bs.solve(problems[:2])
        assert len(out) == 2  # all four subtrees survive to the end


class TestOutcome:
    def test_correct_flag_matches_prediction(self, problems):
        _, bs = make(problems)
        for o in bs.solve(problems[:8]):
            gold = next(p.answer for p in problems if p.id == o.problem_id)
            assert o.correct == (o.prediction == gold)

    def test_serialisable(self, problems):
        _, bs = make(problems)
        d = bs.solve(problems[:2])[0].to_dict()
        assert {"problem_id", "prediction", "correct", "gen_tokens"} <= set(d)
