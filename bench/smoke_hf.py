"""GPU smoke test for HFBackend. Run under slurm; asserts rather than prints.

The load-bearing check is `test_ordering`: the backend reorders sequences by
length for batching efficiency, and if it restored that order incorrectly, every
completion would be attributed to the wrong problem. Accuracy would drop to
chance and look like a modelling result rather than a bug.
"""

import sys

sys.path.insert(0, "src")

from ttc.backends.base import GenRequest
from ttc.backends.hf import HFBackend
from ttc.dataset import extract_answer, load_gsm8k
from ttc.ledger import POLICY, VERIFIER

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


PROMPT = (
    "Solve the math problem step by step. "
    "Put your final numeric answer on the last line as: #### <answer>\n\nProblem: {q}"
)


@check
def test_shape_and_ledger(be, probs):
    reqs = [GenRequest(be.render_chat(PROMPT.format(q=p.question)), n) for p, n in zip(probs[:3], (1, 4, 2))]
    out = be.generate(reqs, temperature=0.8, max_tokens=320)
    assert [len(g) for g in out] == [1, 4, 2], [len(g) for g in out]
    assert be.ledger.by_stage()[POLICY]["calls"] == 7
    assert be.ledger.completion_tokens > 0
    return f"shapes ok, charged {be.ledger.total_tokens} tok over {be.ledger.calls} calls"


@check
def test_ordering(be, probs):
    """Deliberately mixes very short and very long prompts to force reordering."""
    picked = sorted(probs[:12], key=lambda p: len(p.question))
    mixed = [picked[0], picked[-1], picked[1], picked[-2], picked[2]]
    reqs = [GenRequest(be.render_chat(PROMPT.format(q=p.question)), 1) for p in mixed]
    out = be.generate(reqs, temperature=0.0, max_tokens=400)
    # Each completion must correspond to the prompt at the same index. Checked
    # by re-running each prompt alone under greedy decoding and comparing.
    for i, p in enumerate(mixed):
        solo = be.generate([reqs[i]], temperature=0.0, max_tokens=400)[0][0]
        assert solo.text[:60] == out[i][0].text[:60], (
            f"order scrambled at {i}: solo={solo.text[:60]!r} batched={out[i][0].text[:60]!r}"
        )
    return f"order preserved across {len(mixed)} length-mixed prompts"


@check
def test_greedy_accuracy(be, probs):
    """Greedy through the real backend must reproduce the probe's ~0.40."""
    prompts = [be.render_chat(PROMPT.format(q=p.question)) for p in probs[:60]]
    comps = be.greedy(prompts, max_tokens=400)
    acc = sum(extract_answer(c.text) == p.answer for c, p in zip(comps, probs[:60])) / 60
    trunc = sum(c.truncated for c in comps)
    assert 0.25 < acc < 0.60, f"greedy accuracy {acc:.3f} far from the probe's 0.40"
    return f"greedy acc={acc:.3f} on 60, truncated={trunc}, mean_completion_tok={sum(c.completion_tokens for c in comps)/60:.0f}"


@check
def test_sampling_beats_nothing_and_varies(be, probs):
    p = probs[0]
    out = be.generate([GenRequest(be.render_chat(PROMPT.format(q=p.question)), 8)], temperature=0.8, max_tokens=400)[0]
    texts = {c.text for c in out}
    assert len(texts) > 1, "temperature 0.8 produced 8 identical samples"
    return f"8 samples -> {len(texts)} distinct, {len({extract_answer(c.text) for c in out})} distinct answers"


@check
def test_stop_sequence(be, probs):
    """Step-level generation for beam search depends on this."""
    p = probs[0]
    prompt = be.render_chat(PROMPT.format(q=p.question))
    out = be.generate([GenRequest(prompt, 4)], temperature=0.8, max_tokens=400, stop=["\n"])[0]
    assert all("\n" not in c.text for c in out), "stop sequence not honoured"
    full = be.generate([GenRequest(prompt, 4)], temperature=0.8, max_tokens=400)[0]
    assert sum(c.completion_tokens for c in out) < sum(c.completion_tokens for c in full)
    return f"stop honoured; mean tok {sum(c.completion_tokens for c in out)/4:.0f} vs {sum(c.completion_tokens for c in full)/4:.0f} unstopped"


@check
def test_logprob_scoring(be, probs):
    """Confidence must separate correct from incorrect, or the free verifier is useless."""
    right, wrong = [], []
    for p in probs[:15]:
        prompt = be.render_chat(PROMPT.format(q=p.question))
        out = be.generate([GenRequest(prompt, 8)], temperature=0.8, max_tokens=400)[0]
        lps = be.score_logprobs(prompt, [c.text for c in out])
        for c, lp in zip(out, lps):
            if not lp:
                continue
            (right if extract_answer(c.text) == p.answer else wrong).append(sum(lp) / len(lp))
    assert right and wrong, "need both correct and incorrect samples"
    mr, mw = sum(right) / len(right), sum(wrong) / len(wrong)
    assert mr > mw, f"logprob does not separate: correct={mr:.4f} wrong={mw:.4f}"
    return f"mean logprob correct={mr:.4f} (n={len(right)}) > wrong={mw:.4f} (n={len(wrong)})"


@check
def test_logprob_offsets_are_exact(be, probs):
    """Chunked/batched scoring must equal a naive single-sequence computation.

    The batched path pads, slices positions in chunks, and indexes the
    continuation by an offset. An off-by-one there would shift every logprob by
    one token and still return plausible-looking numbers.

    Checked two ways, because an absolute per-token tolerance is the wrong test:
    bf16 matmuls reduce in a different order at a different batch shape, so
    individual tokens can differ by ~0.15 with nothing wrong. What must hold is
    that the *mean* error is tiny, and that the true alignment beats a one-token
    shift by a wide margin. Measured: offset 0 errs by ~0.01, either shift by
    ~0.4.
    """
    import torch

    prompt = be.render_chat(PROMPT.format(q=probs[0].question))
    conts = ["Step 1: add 2 and 3 to get 5.\n#### 5", "The answer is 12.\n#### 12", "#### 7"]
    got = be.score_logprobs(prompt, conts)

    p_ids = be.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    worst_mean, best_ratio = 0.0, 1e9
    for cont, mine in zip(conts, got):
        c_ids = be.tokenizer(cont, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + c_ids], device=be.device)
        with torch.no_grad():
            lg = be.model(input_ids=ids).logits.float()
        ref = torch.log_softmax(lg[0, :-1], dim=-1)
        want = [ref[len(p_ids) - 1 + k, c_ids[k]].item() for k in range(len(c_ids))]
        assert len(mine) == len(want), f"length {len(mine)} vs {len(want)}"

        aligned = sum(abs(a - b) for a, b in zip(mine, want)) / len(want)
        shifted = sum(abs(mine[k] - want[k + 1]) for k in range(len(want) - 1)) / max(
            1, len(want) - 1
        )
        assert aligned < 0.05, f"mean logprob error {aligned:.4f} for {cont!r}"
        assert aligned < shifted / 5, f"alignment ambiguous: {aligned:.4f} vs shifted {shifted:.4f}"
        worst_mean = max(worst_mean, aligned)
        best_ratio = min(best_ratio, shifted / max(aligned, 1e-9))
    return f"mean err <= {worst_mean:.4f}; true offset beats a shift by >= {best_ratio:.0f}x"


@check
def test_scoring_survives_wide_batch(be, probs):
    """The configuration that OOMed: 64 long continuations at once."""
    p = probs[0]
    prompt = be.render_chat(PROMPT.format(q=p.question))
    out = be.generate([GenRequest(prompt, 64)], temperature=0.8, max_tokens=512)[0]
    lps = be.score_logprobs(prompt, [c.text for c in out])
    assert len(lps) == 64 and all(lps)
    import torch

    peak = torch.cuda.max_memory_allocated() / 2**30
    return f"64 continuations scored, peak GPU {peak:.1f} GiB"


@check
def test_scoring_is_not_charged(be, probs):
    before = be.ledger.total_tokens
    prompt = be.render_chat(PROMPT.format(q=probs[0].question))
    be.score_logprobs(prompt, ["Step 1: something.\n#### 5"])
    assert be.ledger.total_tokens == before, "score_logprobs must not bill the ledger"
    return "score_logprobs is free, as documented"


def main():
    probs = load_gsm8k("data", n_train=200, n_val=10, n_test=10)["train"]
    be = HFBackend("Qwen/Qwen2.5-0.5B-Instruct", max_batch=128)
    failures = 0
    for fn in CHECKS:
        try:
            note = fn(be, probs)
            print(f"PASS {fn.__name__}: {note}", flush=True)
        except AssertionError as e:
            failures += 1
            print(f"FAIL {fn.__name__}: {e}", flush=True)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}", flush=True)
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} passed")
    print("LEDGER", be.ledger.to_dict())
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
