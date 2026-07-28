"""Phase-0 probe: measure real A40 sampling throughput and the greedy operating point.

This is throwaway measurement code, not part of the engine. It answers two
questions that decide the experiment's scale:

  1. How many tokens/sec can we sample at batch B?  -> sets N and the test-set size.
  2. What does each candidate policy score greedily? -> sets the operating point.

A policy near 95% leaves no headroom for test-time compute to show anything, and
one near 10% leaves nothing for a verifier to rank. We want the middle.
"""

import argparse
import json
import re
import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def local_path(repo_id: str) -> str:
    """Resolve a repo id to its cached snapshot directory.

    Compute nodes have no egress, so everything must come from cache. Passing a
    local path (rather than a repo id) also dodges a transformers 4.57 bug where
    `_patch_mistral_regex` calls the Hub even under HF_HUB_OFFLINE.
    """
    return snapshot_download(repo_id, local_files_only=True)

PROMPT = (
    "Solve the math problem step by step. "
    "Put your final numeric answer on the last line as: #### <answer>\n\n"
    "Problem: {q}"
)

# Accept the several shapes an instruct model emits a final answer in.
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")
_HASH = re.compile(r"####\s*([-+]?[\d,]*\.?\d+)")
_NUM = re.compile(r"[-+]?[\d,]*\.?\d+")


def extract_answer(text: str):
    for pat in (_HASH, _BOXED):
        m = pat.findall(text)
        if m:
            got = _NUM.findall(m[-1].replace(",", ""))
            if got:
                return _norm(got[-1])
    nums = _NUM.findall(text.replace(",", ""))
    return _norm(nums[-1]) if nums else None


def _norm(s: str):
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else str(v)


def gold_answer(ans: str):
    return _norm(ans.split("####")[-1].strip().replace(",", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n-problems", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--batch-sizes", default="64,256")
    ap.add_argument("--data", default="data/gsm8k_test.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)][: args.n_problems]
    path = local_path(args.model)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    # .to("cuda") rather than device_map=: accelerate is not installed in the
    # shared env, and every model here fits on one 46GiB A40 anyway.
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    print(f"[load] {args.model} in {time.time() - t0:.1f}s", flush=True)

    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(q=r["question"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]

    # --- 1. greedy accuracy: the operating point ---
    correct, done, gen_tokens = 0, 0, 0
    t0 = time.time()
    for i in range(0, len(prompts), 64):
        chunk = prompts[i : i + 64]
        enc = tok(chunk, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.max_new, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        new = out[:, enc["input_ids"].shape[1] :]
        gen_tokens += int((new != tok.pad_token_id).sum())
        for j, text in enumerate(tok.batch_decode(new, skip_special_tokens=True)):
            correct += extract_answer(text) == gold_answer(rows[i + j]["answer"])
            done += 1
        print(f"  greedy {done}/{len(rows)} acc={correct / done:.3f}", flush=True)
    el = time.time() - t0
    print(
        f"[greedy] {args.model} acc={correct / done:.4f} n={done} "
        f"gen_tok={gen_tokens} {gen_tokens / el:.0f} tok/s wall={el:.0f}s",
        flush=True,
    )

    # --- 2. sampling throughput at batch: sets the affordable N ---
    for B in [int(b) for b in args.batch_sizes.split(",")]:
        enc = tok(prompts[:1] * B, return_tensors="pt", padding=True).to("cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.max_new, do_sample=True,
                temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id,
            )
        torch.cuda.synchronize()
        el = time.time() - t0
        new = out[:, enc["input_ids"].shape[1] :]
        ntok = int((new != tok.pad_token_id).sum())
        print(
            f"[sample] B={B} {ntok} tok in {el:.1f}s = {ntok / el:.0f} tok/s "
            f"| mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
