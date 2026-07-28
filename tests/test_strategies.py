"""Aggregation rules and curve machinery.

Built on hand-constructed pools rather than the mock backend, so each test pins
one behaviour exactly. The interesting cases are the ones where the rules
*disagree* — that disagreement is the entire subject of the benchmark.
"""

import pytest

from ttc.analysis import (
    CurvePoint,
    bootstrap_ci,
    coverage_at_n,
    curve,
    paired_bootstrap,
    pareto_frontier,
    tokens_to_reach,
)
from ttc.sampling import ProblemPool, Sample
from ttc.strategies.aggregate import BestOfN, FirstSample, MajorityVote, WeightedVote, build
from ttc.verifiers.base import OracleVerifier
from ttc.verifiers.logprob import LogprobVerifier


def mk(answer, *, logprob=-0.3, tokens=100, truncated=False, score=None, score_tok=0):
    s = Sample(
        text=f"#### {answer}", answer=answer, prompt_tokens=0,
        completion_tokens=tokens, truncated=truncated, mean_logprob=logprob,
    )
    if score is not None:
        s.scores["v"] = score
        s.score_tokens["v"] = score_tok
    return s


def pool(samples, gold="10", pid="p0"):
    return ProblemPool(pid, "q?", gold, samples)


class TestMajorityVote:
    def test_picks_the_mode(self):
        d = MajorityVote().aggregate([mk("10"), mk("10"), mk("7")])
        assert d.prediction == "10" and d.meta["votes"] == 2

    def test_attractor_error_can_beat_truth(self):
        """The failure mode self-consistency actually has, and must keep having."""
        d = MajorityVote().aggregate([mk("10"), mk("7"), mk("7"), mk("7")])
        assert d.prediction == "7"

    def test_abstentions_do_not_win(self):
        d = MajorityVote().aggregate([mk(None), mk(None), mk("10")])
        assert d.prediction == "10" and d.meta["n_voted"] == 1

    def test_all_abstain(self):
        d = MajorityVote().aggregate([mk(None), mk(None)])
        assert d.prediction is None

    def test_tie_breaks_to_earliest_not_to_confidence(self):
        # Confidence must not leak in, or self_consistency stops being verifier-free.
        d = MajorityVote().aggregate([mk("10", logprob=-9.0), mk("7", logprob=-0.01)])
        assert d.prediction == "10"

    def test_agreement_reported(self):
        d = MajorityVote().aggregate([mk("10"), mk("10"), mk("10"), mk("7")])
        assert d.meta["agreement"] == pytest.approx(0.75)

    def test_empty(self):
        assert MajorityVote().aggregate([]).prediction is None


class TestBestOfN:
    def test_takes_top_scored(self):
        d = BestOfN("v").aggregate([mk("7", score=0.1), mk("10", score=0.9)])
        assert d.prediction == "10"

    def test_one_confident_wrong_sample_beats_a_correct_majority(self):
        """Best-of-N's characteristic fragility: it stakes all on one sample."""
        samples = [mk("10", score=0.5) for _ in range(5)] + [mk("7", score=0.99)]
        assert BestOfN("v").aggregate(samples).prediction == "7"
        # The vote-based rule is unmoved by the same outlier.
        assert MajorityVote().aggregate(samples).prediction == "10"

    def test_missing_scores(self):
        assert BestOfN("v").aggregate([mk("10")]).prediction is None


class TestWeightedVote:
    def test_cluster_of_good_beats_single_better(self):
        """Where weighting earns its keep: agreement plus quality."""
        samples = [mk("10", score=1.0), mk("10", score=1.0), mk("7", score=1.4)]
        assert WeightedVote("v").aggregate(samples).prediction == "10"
        assert BestOfN("v").aggregate(samples).prediction == "7"

    def test_invariant_to_score_offset(self):
        """Softmax normalisation: a verifier's scale must not change the winner."""
        base = [mk("10", score=0.8), mk("10", score=0.7), mk("7", score=1.0)]
        shifted = [mk("10", score=-99.2), mk("10", score=-99.3), mk("7", score=-99.0)]
        assert (
            WeightedVote("v").aggregate(base).prediction
            == WeightedVote("v").aggregate(shifted).prediction
        )

    def test_skips_unparseable(self):
        d = WeightedVote("v").aggregate([mk(None, score=5.0), mk("10", score=0.1)])
        assert d.prediction == "10"


class TestCost:
    def test_charges_every_sample_including_discarded(self):
        samples = [mk("10", tokens=100) for _ in range(8)]
        assert FirstSample().cost(samples) == 800

    def test_verifier_tokens_are_added(self):
        samples = [mk("10", tokens=100, score=1.0, score_tok=40) for _ in range(4)]
        assert BestOfN("v").cost(samples) == 4 * 140
        # The free rule pays only for generation.
        assert MajorityVote().cost(samples) == 400


class TestCurves:
    @pytest.fixture
    def pools(self):
        # 12 problems; each has 8 samples, `i` of which are correct.
        out = []
        for i in range(12):
            correct = [mk("10", logprob=-0.2, tokens=50) for _ in range(i % 8)]
            wrong = [mk("7", logprob=-0.6, tokens=50) for _ in range(8 - (i % 8))]
            out.append(pool(correct + wrong, pid=f"p{i}"))
        LogprobVerifier().score_pools(out)
        return out

    def test_accuracy_and_cost_both_rise_with_n(self, pools):
        pts = curve(pools, MajorityVote(), [1, 2, 4, 8], replicates=8)
        assert [p.n for p in pts] == [1, 2, 4, 8]
        costs = [p.mean_tokens for p in pts]
        assert costs == sorted(costs) and costs[-1] > costs[0]

    def test_coverage_is_monotone_and_bounds_accuracy(self, pools):
        pts = curve(pools, MajorityVote(), [1, 2, 4, 8], replicates=8)
        cov = [p.coverage for p in pts]
        assert cov == sorted(cov)
        for p in pts:
            assert p.accuracy <= p.coverage + 1e-9

    def test_oracle_best_of_n_equals_coverage(self, pools):
        """Definitional check that ties the ceiling to the selection rule."""
        OracleVerifier().score_pools(pools)
        pts = curve(pools, BestOfN("oracle"), [1, 2, 4, 8], replicates=8)
        for p in pts:
            assert p.accuracy == pytest.approx(p.coverage, abs=1e-9)

    def test_strategies_see_identical_subsets(self, pools):
        """Pairing: the same (problem, n, replicate) must yield the same draw."""
        a = curve(pools, MajorityVote(), [4], replicates=8, seed=3)[0]
        b = curve(pools, MajorityVote(), [4], replicates=8, seed=3)[0]
        assert a.per_problem == b.per_problem
        assert a.mean_tokens == b.mean_tokens

    def test_per_problem_length_matches(self, pools):
        pts = curve(pools, MajorityVote(), [4], replicates=4)
        assert len(pts[0].per_problem) == len(pools)


class TestStats:
    def test_paired_bootstrap_finds_a_real_gap(self):
        a = [1.0] * 40 + [0.0] * 10
        b = [0.0] * 40 + [0.0] * 10
        res = paired_bootstrap(a, b, n_boot=2000)
        assert res["delta"] == pytest.approx(0.8) and res["p"] < 0.01
        assert res["ci"][0] > 0

    def test_paired_bootstrap_calls_a_tie_a_tie(self):
        vals = [1.0, 0.0] * 25
        res = paired_bootstrap(vals, list(vals), n_boot=2000)
        assert res["delta"] == 0.0 and res["p"] > 0.5

    def test_mismatched_lengths_rejected(self):
        with pytest.raises(ValueError):
            paired_bootstrap([1.0], [1.0, 0.0])

    def test_ci_brackets_the_mean(self):
        vals = [1.0] * 30 + [0.0] * 30
        lo, hi = bootstrap_ci(vals, n_boot=2000)
        assert lo < 0.5 < hi


class TestPareto:
    def test_drops_dominated_points(self):
        a = CurvePoint("cheap_good", 1, 0.5, 100, 0.5)
        b = CurvePoint("dear_worse", 4, 0.4, 400, 0.9)   # costs more, scores less
        c = CurvePoint("dear_better", 8, 0.7, 800, 0.9)
        front = pareto_frontier([a, b, c])
        assert [p.strategy for p in front] == ["cheap_good", "dear_better"]

    def test_tokens_to_reach(self):
        points = [CurvePoint("s", 1, 0.3, 100, 0.3), CurvePoint("s", 4, 0.6, 400, 0.8)]
        assert tokens_to_reach(points, 0.5) == 400
        assert tokens_to_reach(points, 0.99) is None


def test_build_by_name():
    assert build("self_consistency").name == "self_consistency"
    assert build("best_of_n", "prm").verifier == "prm"
    with pytest.raises(ValueError):
        build("nope")


class TestAUC:
    """AUC is how a verifier's quality is reported; it must be exact."""

    def test_perfect_separation(self):
        from ttc.analysis import roc_auc
        assert roc_auc([0.1, 0.2, 0.9, 1.0], [0, 0, 1, 1]) == 1.0

    def test_inverted(self):
        from ttc.analysis import roc_auc
        assert roc_auc([0.9, 1.0, 0.1, 0.2], [0, 0, 1, 1]) == 0.0

    def test_all_ties_is_chance(self):
        from ttc.analysis import roc_auc
        assert roc_auc([0.5] * 6, [1, 0, 1, 0, 1, 0]) == 0.5

    def test_single_class_is_nan_not_chance(self):
        import math
        from ttc.analysis import roc_auc
        assert math.isnan(roc_auc([0.1, 0.9], [1, 1]))

    def test_matches_hand_computation(self):
        from ttc.analysis import roc_auc
        # pos={2,3}, neg={1,4}: pairs (2>1),(2<4),(3>1),(3<4) -> 2/4
        assert roc_auc([1, 2, 3, 4], [0, 1, 1, 0]) == 0.5
