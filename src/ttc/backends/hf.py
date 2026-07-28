"""The real backend: batched sampling from a local HuggingFace causal LM.

Everything reported in this project is generated here. Three things it has to
get right, because each one silently corrupts results if it is wrong:

*Left padding.* Decoder-only models must be left-padded for batched generation,
or short prompts emit from a position full of pad tokens and produce garbage
that still parses as an answer.

*Length bucketing.* HF `generate` advances every sequence in a batch in lockstep
until all finish, so one long straggler makes the whole batch pay its length.
Sorting by prompt length before batching cuts that waste substantially.

*Honest token counts.* Reported completion tokens are each sequence's own length
up to its EOS, not the batch's padded width. See `_charge` for why.
"""

from __future__ import annotations

import os
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..ledger import POLICY, TokenLedger
from .base import Completion, GenRequest, LLMBackend


def resolve_model_path(model_id: str) -> str:
    """Repo id -> cached snapshot directory.

    Compute nodes on this cluster have no egress, so weights must already be in
    the HF cache. Passing a *local path* onward also sidesteps a transformers
    4.57 bug where tokenizer loading calls the Hub even under HF_HUB_OFFLINE.
    """
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(model_id, local_files_only=True)


class HFBackend(LLMBackend):
    """Batched sampling from a local causal LM on one GPU."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        *,
        ledger: TokenLedger | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_batch: int = 256,
        score_batch: int = 32,
        score_chunk: int = 64,
    ):
        super().__init__(ledger)
        self.name = f"hf:{model_id}"
        self.model_id = model_id
        self.device = device
        self.max_batch = max_batch
        # Scoring is far more memory-hungry per sequence than generation:
        # generation holds a KV cache, scoring holds full-vocabulary logits for
        # every position at once. Hence a separate, much smaller batch.
        self.score_batch = score_batch
        self.score_chunk = score_chunk

        path = resolve_model_path(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id

    # --- prompting -------------------------------------------------------
    def render_chat(self, user_message: str, system: str | None = None) -> str:
        """Apply the model's chat template, returning a plain string.

        Strategies work with rendered strings rather than message lists so that
        tree search can append a partial solution directly onto the prompt and
        have the model continue it, which a message-list API cannot express.
        """
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user_message}
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    # --- generation ------------------------------------------------------
    def generate(
        self,
        requests: Sequence[GenRequest],
        *,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_tokens: int = 512,
        stop: Sequence[str] | None = None,
        seed: int | None = None,
        stage: str = POLICY,
    ) -> list[list[Completion]]:
        if not requests:
            return []
        if seed is not None:
            torch.manual_seed(seed)

        # Flatten (request, n) into individual sequences, remembering where each
        # belongs so results can be regrouped in request order.
        flat: list[tuple[int, str]] = []
        for i, req in enumerate(requests):
            flat.extend((i, req.prompt) for _ in range(req.n))

        # Length-bucket so each batch pads to a similar width, then restore order.
        order = sorted(range(len(flat)), key=lambda j: len(flat[j][1]))
        out: list[Completion | None] = [None] * len(flat)
        for start in range(0, len(order), self.max_batch):
            idxs = order[start : start + self.max_batch]
            for j, comp in zip(idxs, self._run_batch(
                [flat[j][1] for j in idxs], temperature, top_p, max_tokens, stop
            )):
                out[j] = comp

        grouped: list[list[Completion]] = [[] for _ in requests]
        for (req_i, _), comp in zip(flat, out):
            assert comp is not None
            grouped[req_i].append(comp)

        self._charge(stage, grouped)
        return grouped

    def _run_batch(
        self,
        prompts: list[str],
        temperature: float,
        top_p: float,
        max_tokens: int,
        stop: Sequence[str] | None,
    ) -> list[Completion]:
        enc = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.device)
        prompt_width = enc["input_ids"].shape[1]
        # Per-sequence true prompt length, ignoring left padding.
        prompt_lens = enc["attention_mask"].sum(dim=1).tolist()

        greedy = temperature <= 1e-6
        kwargs = dict(
            max_new_tokens=max_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=not greedy,
        )
        if not greedy:
            kwargs.update(temperature=temperature, top_p=top_p)

        with torch.no_grad():
            seqs = self.model.generate(**enc, **kwargs)

        new_tokens = seqs[:, prompt_width:]
        completions: list[Completion] = []
        for row, plen in zip(new_tokens, prompt_lens):
            ids = row.tolist()
            # Trim at the first EOS; everything after it is padding.
            if self.tokenizer.eos_token_id in ids:
                ids = ids[: ids.index(self.tokenizer.eos_token_id)]
                reason = "stop"
            else:
                reason = "length"
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            n_generated = len(ids)

            if stop:
                cut = min(
                    (text.index(s) for s in stop if s in text), default=None
                )
                if cut is not None:
                    text = text[:cut]
                    # Re-count: a strategy that stops at a step boundary only
                    # consumes up to that boundary.
                    n_generated = self.count_tokens(text)
                    reason = "stop_sequence"

            completions.append(
                Completion(
                    text=text,
                    prompt_tokens=int(plen),
                    completion_tokens=n_generated,
                    finish_reason=reason,
                )
            )
        return completions

    def _charge(self, stage: str, grouped: list[list[Completion]]) -> None:
        """Bill the ledger for this call.

        Completion tokens are each sequence's own generated length, not the
        padded batch width. Padding waste is an artifact of HF's lockstep
        batching — a continuous-batching server would not incur it — so charging
        it would make the measurement a property of this harness rather than of
        the strategy under test. Everything the *strategy* asked for is charged,
        including samples it goes on to discard.
        """
        prompt_tokens = sum(c.prompt_tokens for g in grouped for c in g)
        completion_tokens = sum(c.completion_tokens for g in grouped for c in g)
        calls = sum(len(g) for g in grouped)
        self.ledger.charge(stage, prompt_tokens, completion_tokens, calls)

    # --- scoring ---------------------------------------------------------
    def score_logprobs(self, prompt: str, continuations: Sequence[str]) -> list[list[float]]:
        """Per-token logprobs of each continuation under teacher forcing.

        Computed in a separate forward pass rather than captured during
        sampling, which keeps memory bounded (holding logits for every step of a
        256-wide batch over a 152k vocabulary would need tens of GiB).

        This pass is deliberately **not** charged to the ledger: it recovers
        information that a real serving stack returns alongside the sampled
        tokens for free, so billing it would overstate the cost of any strategy
        that uses model confidence. The extra compute is an artifact of how this
        harness recovers it, not a cost of the method.

        Memory is the whole difficulty. A full `log_softmax` over
        [batch, positions, 152k vocab] in float32 is tens of GiB and OOMs an
        A40 immediately, so the logprob of each *chosen* token is computed as
        `logit - logsumexp(logits)` over short slices of positions. Nothing
        larger than [score_batch, score_chunk, vocab] is ever materialised.
        """
        results: list[list[float]] = []
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        pad = self.tokenizer.pad_token_id
        for start in range(0, len(continuations), self.score_batch):
            chunk = continuations[start : start + self.score_batch]
            rows = [
                prompt_ids + self.tokenizer(c, add_special_tokens=False)["input_ids"] for c in chunk
            ]
            width = max(len(r) for r in rows)
            # Right-padded: causal attention means real tokens never attend to
            # trailing pads, and it keeps each row's offsets easy to slice.
            batch = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=self.device)
            mask = torch.tensor(
                [[1] * len(r) + [0] * (width - len(r)) for r in rows], device=self.device
            )
            with torch.no_grad():
                logits = self.model(input_ids=batch, attention_mask=mask).logits
                targets = batch[:, 1:]
                picked = torch.empty(targets.shape, dtype=torch.float32, device=self.device)
                for t0 in range(0, targets.shape[1], self.score_chunk):
                    t1 = min(t0 + self.score_chunk, targets.shape[1])
                    sl = logits[:, t0:t1].float()
                    tgt = targets[:, t0:t1].unsqueeze(-1)
                    picked[:, t0:t1] = sl.gather(2, tgt).squeeze(-1) - torch.logsumexp(sl, dim=-1)
                    del sl
                del logits

            for i, row in enumerate(rows):
                n_cont = len(row) - len(prompt_ids)
                # Continuation token j sits at index len(prompt)+j, and its
                # logprob is predicted from position len(prompt)+j-1.
                lo = len(prompt_ids) - 1
                results.append(picked[i, lo : lo + n_cont].tolist() if n_cont > 0 else [])
        return results
