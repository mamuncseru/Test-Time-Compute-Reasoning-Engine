"""Is score_logprobs correctly aligned, and does padding side matter?

Two questions, deliberately separated:

1. **Alignment.** Compare the returned logprobs against a reference at offsets
   -1, 0, +1. If offset 0 is not dramatically the best, the indexing is wrong.
   This is robust to bf16 noise in a way an absolute tolerance is not.

2. **Padding side.** A raw `model(...)` call does not derive position_ids from
   the attention mask, so left-padded real tokens receive RoPE positions shifted
   by the pad count. Right padding keeps them at 0..len-1. This measures how
   much that actually distorts the scores.
"""

import sys

sys.path.insert(0, "src")

import torch

from ttc.backends.base import GenRequest
from ttc.backends.hf import HFBackend
from ttc.dataset import load_gsm8k
from ttc.prompts import solve_prompt


def reference(be, prompt, cont):
    """Unpadded, batch-1, float32 reference. No padding, no batching effects."""
    p_ids = be.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = be.tokenizer(cont, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p_ids + c_ids], device=be.device)
    with torch.no_grad():
        lg = be.model(input_ids=ids).logits.float()
    lp = torch.log_softmax(lg[0, :-1], dim=-1)
    return [lp[len(p_ids) - 1 + k, c_ids[k]].item() for k in range(len(c_ids))], len(p_ids), c_ids


def left_padded_score(be, prompt, conts):
    """The previous implementation: left padding, take the trailing slice."""
    p_ids = be.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    rows = [p_ids + be.tokenizer(c, add_special_tokens=False)["input_ids"] for c in conts]
    width = max(len(r) for r in rows)
    pad = be.tokenizer.pad_token_id
    batch = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=be.device)
    mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=be.device)
    out = []
    with torch.no_grad():
        logits = be.model(input_ids=batch, attention_mask=mask).logits
        tgt = batch[:, 1:]
        picked = torch.empty(tgt.shape, dtype=torch.float32, device=be.device)
        for t0 in range(0, tgt.shape[1], 64):
            t1 = min(t0 + 64, tgt.shape[1])
            sl = logits[:, t0:t1].float()
            picked[:, t0:t1] = sl.gather(2, tgt[:, t0:t1].unsqueeze(-1)).squeeze(
                -1
            ) - torch.logsumexp(sl, dim=-1)
    for i, r in enumerate(rows):
        n = len(r) - len(p_ids)
        out.append(picked[i, -n:].tolist())
    return out


def main():
    probs = load_gsm8k("data", n_train=30, n_val=5, n_test=5)["train"]
    be = HFBackend("Qwen/Qwen2.5-0.5B-Instruct", max_batch=64)
    prompt = be.render_chat(solve_prompt(probs[0].question))

    # Real generations of differing lengths, so padding is actually exercised.
    comps = be.generate([GenRequest(prompt, 6)], temperature=0.9, max_tokens=200, seed=1)[0]
    conts = sorted({c.text for c in comps}, key=len)[:4]
    print(f"continuation token lengths: {[be.count_tokens(c) for c in conts]}\n")

    mine = be.score_logprobs(prompt, conts)
    left = left_padded_score(be, prompt, conts)

    print(f"{'cont':>5} {'off=-1':>9} {'off=0':>9} {'off=+1':>9} {'leftpad':>9} {'refmean':>9} {'mymean':>9} {'leftmean':>9}")
    for i, c in enumerate(conts):
        ref, n_prompt, c_ids = reference(be, prompt, c)
        errs = {}
        for off in (-1, 0, 1):
            pairs = [
                (mine[i][k], ref[k + off])
                for k in range(len(ref))
                if 0 <= k + off < len(ref) and k < len(mine[i])
            ]
            errs[off] = sum(abs(a - b) for a, b in pairs) / max(1, len(pairs))
        lp_err = sum(abs(a - b) for a, b in zip(left[i], ref)) / max(1, len(ref))
        print(
            f"{i:>5} {errs[-1]:>9.4f} {errs[0]:>9.4f} {errs[1]:>9.4f} {lp_err:>9.4f} "
            f"{sum(ref) / len(ref):>9.4f} {sum(mine[i]) / len(mine[i]):>9.4f} "
            f"{sum(left[i]) / len(left[i]):>9.4f}"
        )

    print("\nVERDICT")
    ok = True
    for i, c in enumerate(conts):
        ref, _, _ = reference(be, prompt, c)
        e0 = sum(abs(a - b) for a, b in zip(mine[i], ref)) / len(ref)
        e1 = sum(
            abs(mine[i][k] - ref[k + 1]) for k in range(len(ref) - 1)
        ) / max(1, len(ref) - 1)
        if not (e0 < e1 / 3):
            ok = False
    print(f"alignment correct (offset 0 clearly best): {ok}")


if __name__ == "__main__":
    main()
