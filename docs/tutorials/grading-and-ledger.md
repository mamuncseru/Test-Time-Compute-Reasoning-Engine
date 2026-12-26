# 01 · Grading and the token ledger

Before running any search strategy, two foundations have to be rock solid:
the **y-axis** (exact-match grading, with no LLM judge) and the **x-axis**
(`TokenLedger`, the single source of truth for compute spent).

Make sure `PYTHONPATH=src` is exported and `./scripts/fetch_data.sh` has been
run.

---

## 1. Normalise and extract answers

`src/ttc/dataset.py` prefers explicit answer markers (`#### N`, `\boxed{N}`,
`the answer is N`) and falls back to the last parseable number when no marker
is present. A completion with no number returns `None` and grades as `False`.

```python
from ttc.dataset import extract_answer, grade, normalize_number

for raw in ["$1,200.00", "18.0", " -42 ", "not a number"]:
    print(f"normalize_number({raw!r}) -> {normalize_number(raw)!r}")

samples = [
    "Step 1: 3 * 6 = 18.\n#### 18",
    "Therefore the final answer is $1,000.00.",
    "We compute \\boxed{42} apples.",
    "I ran out of tokens before finishing...",
]
for text in samples:
    ans = extract_answer(text)
    print(f"{ans!r:<8} grade(18)={grade(ans, '18')}  <- {text!r}")
```

```text
normalize_number('$1,200.00') -> '1200'
normalize_number('18.0') -> '18'
normalize_number(' -42 ') -> '-42'
normalize_number('not a number') -> None
'18'     grade(18)=True  <- 'Step 1: 3 * 6 = 18.\n#### 18'
'1000'   grade(18)=False  <- 'Therefore the final answer is $1,000.00.'
'42'     grade(18)=False  <- 'We compute \boxed{42} apples.'
None     grade(18)=False  <- 'I ran out of tokens before finishing...'
```

---

## 2. Load the three disjoint splits

GSM8K ships only `train` and `test`. `load_gsm8k` carves `train` and `val` from
disjoint halves of `gsm8k_train.jsonl` and subsamples `test` deterministically
from `gsm8k_test.jsonl`:

```python
from ttc.dataset import load_gsm8k

splits = load_gsm8k("data", n_train=200, n_val=100, n_test=60)
print({k: len(v) for k, v in splits.items()})
p0 = splits["test"][0]
print("first test problem:", p0.id, "gold=", p0.answer)
```

```text
{'train': 200, 'val': 100, 'test': 60}
first test problem: test-00037 gold= 2
```

---

## 3. Watch a backend charge the ledger

Every `LLMBackend` owns a `TokenLedger` and charges it inside `generate()`.
Use `mark = len(backend.ledger)` and `backend.ledger.since(mark)` to inspect
the exact cost of a block of calls:

```python
from ttc.backends.base import GenRequest
from ttc.backends.mock import MockBackend
from ttc.dataset import extract_answer, load_gsm8k
from ttc.prompts import solve_prompt

splits = load_gsm8k("data", n_train=200, n_val=100, n_test=60)
backend = MockBackend(splits["test"], seed=0)

mark = len(backend.ledger)
prompts = [solve_prompt(p.question) for p in splits["test"][:5]]
groups = backend.generate([GenRequest(pr, 4) for pr in prompts], temperature=0.8, seed=0)

sub = backend.ledger.since(mark)
print("calls:", sub.calls, "prompt:", sub.prompt_tokens, "completion:", sub.completion_tokens, "total:", sub.total_tokens)
print("by_stage:", sub.by_stage())
print("first completion answer:", extract_answer(groups[0][0].text), "gold:", splits["test"][0].answer)
```

```text
calls: 20 prompt: 1804 completion: 868 total: 2672
by_stage: {'policy': {'prompt_tokens': 1804, 'completion_tokens': 868, 'total': 2672, 'calls': 20}}
first completion answer: 6 gold: 2
```

Notice that 5 problems × 4 samples = 20 calls, and every prompt and completion
token is recorded under the `policy` stage automatically. Next,
[Tutorial 02](shared-pool.md) turns a pool of samples into accuracy-vs-tokens
curves.
