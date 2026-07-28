"""Prompt construction.

Kept in one place because the prompt is a confound: if two strategies use
different prompts, their accuracy difference is not attributable to the search.
Every strategy in this project solves with `SOLVE`, and the only variation is
`STEPWISE`, which asks for explicitly numbered steps so tree search has
boundaries to expand on.

Prompt tokens are charged, so prompt length is a real cost. That is why these
are terse and zero-shot: an 8-shot prompt would add ~900 tokens to *every*
sample, which at N=64 dominates the budget and would be charged to best-of-N.
"""

from __future__ import annotations

SOLVE = (
    "Solve the math problem step by step. "
    "Put your final numeric answer on the last line as: #### <answer>\n\n"
    "Problem: {question}"
)

# Tree search needs the model to emit separable steps it can branch between.
STEPWISE = (
    "Solve the math problem one step at a time. "
    "Write each step on its own line, starting with 'Step 1:', 'Step 2:', and so on. "
    "Keep each step short. "
    "When you have the result, write the final numeric answer on the last line "
    "as: #### <answer>\n\n"
    "Problem: {question}"
)

# The step delimiter used to split a completion into search nodes.
STEP_SEP = "\n"


def solve_prompt(question: str, stepwise: bool = False) -> str:
    return (STEPWISE if stepwise else SOLVE).format(question=question)
