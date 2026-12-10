"""E1b - E1 at the notebook's original budget: 10,000 labels for OWAD, 10,000 new rows for retraining.

The notebook's saved retraining output (ROC AUC 0.790) is left over from an earlier
run in which the budget was 10,000: the notebook's first commit (12 Jan 2023) has the
same retraining output, character for character, with ``ohd_bgt = 10000``. On 16 Jan
2023 the authors raised the budget to 20,000 and re-ran the cells up to OWAD, but not
the retraining cell. With upstream's pinned libraries, retraining on 10,000 new rows
reproduces that output; see docs/METHODS.md section 7.1.

So the claim that retraining "actually has a negative effect" was made at 10,000.
E1b re-runs E1 unchanged apart from the budget, for the same 21 seeds; each seed's
starting detector is the same as in E1, so "No update" repeats E1's values.

Run:  python experiments/e1b_notebook_10k.py
"""
from __future__ import annotations

from e1_notebook_protocol import main

if __name__ == "__main__":
    main(budget=10_000, out="e1b_notebook_10k.jsonl")
