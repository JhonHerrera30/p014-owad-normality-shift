#!/usr/bin/env bash
# Runs every check and experiment in order, then draws the figures (about 5 hours on a
# MacBook Air M2). Safe to re-run: each experiment skips the runs already recorded in
# results/*.jsonl; delete a file there to re-run that experiment from scratch.
#
#   ./run_all.sh            (uses .venv/bin/python, or $PYTHON if set)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
mkdir -p results/logs

"$PY" checks/sanity.py                        2>&1 | tee results/logs/sanity.log
"$PY" checks/check_regulariser.py             2>&1 | tee results/logs/check_regulariser.log
"$PY" checks/check_penalty_strength.py        2>&1 | tee results/logs/check_penalty_strength.log
"$PY" experiments/e1_notebook_protocol.py     2>&1 | tee results/logs/e1.log
"$PY" experiments/e1b_notebook_10k.py         2>&1 | tee results/logs/e1b.log
"$PY" experiments/e3_shift_detection.py       2>&1 | tee results/logs/e3.log
"$PY" experiments/e3b_fixed_bins.py           2>&1 | tee results/logs/e3b.log
"$PY" experiments/e2_label_budget.py          2>&1 | tee results/logs/e2.log
"$PY" experiments/e2b_paper_adapter.py        2>&1 | tee results/logs/e2b.log
"$PY" experiments/e4_bgl_notebook.py          2>&1 | tee results/logs/e4.log
"$PY" experiments/make_figures.py             2>&1 | tee results/logs/figures.log
