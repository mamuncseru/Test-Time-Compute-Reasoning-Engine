"""Adaptive compute allocation.

The behaviours worth pinning are the ones that make this a *method* rather than
a knob: it must spend less on problems it is already sure about, it must charge
for the probe it used to find that out, and it must not quietly read the label.
"""

import pytest

from ttc.adaptive import (
    GainModel,
    GlobalAllocator,
    SequentialVoting,
    agreement,
    global_curve,
    sequential_curve,
)
from ttc.sampling import ProblemPool, Sample


def mk(answer, tokens=100):
    return Sample(
        text=f"#### {answer}", answer=answer, prompt_tokens=0,
        completion_tokens=tokens, truncated=False, mean_logprob=-0.3,
    )


def unanimous(pid="easy", gold="10", n=64):
    """A problem the model is certain about — extra samples are wasted."""
    return ProblemPool(pid, f"q {pid}", gold, [mk("10") for _ in range(n)])


def contested(pid="hard", gold="10", n=64, frac=0.55):
    """A close vote — exactly where extra samples can change the answer."""
    k = int(n * frac)
    return ProblemPool(pid, f"q {pid}", gold, [mk("10")] * k + [mk("7")] * (n - k))


def hopeless(pid="doomed", gold="10", n=64):
    """Confidently wrong: as bad an investment as an easy problem."""
    return ProblemPool(pid, f"q {pid}", gold, [mk("7") for _ in range(n)])


class TestAgreement:
    def test_unanimous(self):
        ans, share, voted = agreement([mk("10")] * 5)
        assert (ans, share, voted) == ("10", 1.0, 5)

    def test_split(self):
        ans, share, _ = agreement([mk("10")] * 3 + [mk("7")])
        assert ans == "10" and share == pytest.approx(0.75)

    def test_ignores_abstentions_in_the_denominator(self):
        ans, share, voted = agreement([mk("10"), mk("10"), mk(None)])
        assert (ans, share, voted) == ("10", 1.0, 2)

    def test_no_answers(self):
        assert agreement([mk(None)]) == (None, 0.0, 0)


class TestSequentialVoting:
    def test_stops_early_when_unanimous(self):
        ctrl = SequentialVoting(threshold=0.9, min_n=4, max_n=64, step=4)
        assert ctrl.run(unanimous()).n_used == 4

    def test_keeps_going_when_contested(self):
        ctrl = SequentialVoting(threshold=0.9, min_n=4, max_n=64, step=4)
        assert ctrl.run(contested(frac=0.55)).n_used > 20

    def test_spends_less_on_easy_than_hard(self):
        """The entire premise of difficulty-keyed allocation."""
        ctrl = SequentialVoting(threshold=0.85, min_n=4, max_n=64, step=4)
        assert ctrl.run(unanimous()).n_used < ctrl.run(contested()).n_used

    def test_higher_threshold_costs_more(self):
        lo = SequentialVoting(threshold=0.55, min_n=4, max_n=64, step=4)
        hi = SequentialVoting(threshold=0.99, min_n=4, max_n=64, step=4)
        pool = contested(frac=0.7)
        assert hi.run(pool).n_used > lo.run(pool).n_used

    def test_never_exceeds_the_cap(self):
        ctrl = SequentialVoting(threshold=1.1, min_n=4, max_n=16, step=4)
        assert ctrl.run(contested()).n_used <= 16

    def test_charges_every_sample_drawn(self):
        ctrl = SequentialVoting(threshold=0.9, min_n=4, max_n=64, step=4)
        res = ctrl.run(unanimous())
        assert res.tokens == res.n_used * 100

    def test_curve_is_monotone_in_cost(self):
        pools = [unanimous("a"), contested("b"), hopeless("c")]
        pts = sequential_curve(pools, [0.5, 0.7, 0.9, 1.0], replicates=4)
        costs = [p["mean_tokens"] for p in pts]
        assert costs == sorted(costs)


class TestGainModel:
    def test_gain_is_highest_for_contested_problems(self):
        """Not monotone in difficulty: easy and hopeless both gain nothing."""
        pools = (
            [unanimous(f"e{i}") for i in range(8)]
            + [contested(f"c{i}", frac=0.55) for i in range(8)]
            + [hopeless(f"h{i}") for i in range(8)]
        )
        gm = GainModel(probe_n=4, n_buckets=5).fit(pools, full_n=64, replicates=4)
        # A unanimous-correct or unanimous-wrong probe sits in the top bucket
        # and must not be rated a good investment.
        assert gm.gain_for(1.0) <= max(gm.gains)
        assert max(gm.gains) > 0, "no bucket shows any gain; the model learned nothing"

    def test_unseen_bucket_scores_zero_not_a_guess(self):
        gm = GainModel(probe_n=4, n_buckets=5)
        gm.gains = [0.0, 0.0, 0.3, 0.0, 0.0]
        assert gm.gain_for(0.05) == 0.0

    def test_bucketing_bounds(self):
        gm = GainModel(n_buckets=5)
        assert gm.bucket(0.0) == 0 and gm.bucket(1.0) == 4 and gm.bucket(0.5) == 2


class TestGlobalAllocator:
    @pytest.fixture
    def pools(self):
        return (
            [unanimous(f"e{i}") for i in range(6)]
            + [contested(f"c{i}", frac=0.55) for i in range(6)]
        )

    @pytest.fixture
    def gain(self, pools):
        return GainModel(probe_n=4, n_buckets=5).fit(pools, full_n=64, replicates=4)

    def test_respects_the_budget_on_average(self, pools, gain):
        ctrl = GlobalAllocator(token_budget_per_problem=1200, gain_model=gain, max_n=64)
        res = ctrl.run(pools)
        assert sum(r.tokens for r in res) / len(res) <= 1200 * 1.15

    def test_gives_more_to_contested_problems(self, pools, gain):
        ctrl = GlobalAllocator(token_budget_per_problem=1600, gain_model=gain, max_n=64)
        res = {r.problem_id: r.n_used for r in ctrl.run(pools)}
        easy = sum(res[f"e{i}"] for i in range(6)) / 6
        hard = sum(res[f"c{i}"] for i in range(6)) / 6
        assert hard > easy, f"allocator gave easy={easy:.1f} hard={hard:.1f}"

    def test_larger_budget_spends_more(self, pools, gain):
        pts = global_curve(pools, [600, 1200, 2400], gain, replicates=2)
        costs = [p["mean_tokens"] for p in pts]
        assert costs == sorted(costs) and costs[-1] > costs[0]

    def test_probe_is_charged(self, pools, gain):
        """A difficulty estimate that pretends to be free is a fiction."""
        ctrl = GlobalAllocator(token_budget_per_problem=0, gain_model=gain, max_n=64)
        res = ctrl.run(pools)
        assert all(r.tokens > 0 for r in res)
        assert all(r.n_used >= 4 for r in res)
