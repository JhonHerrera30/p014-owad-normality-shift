# Where the Kyoto notebook's saved retraining result comes from: logs

Evidence for [`docs/METHODS.md`, section 7.1](../../docs/METHODS.md#71-the-notebooks-saved-output-explained).
Every run below uses upstream's pinned library versions (torch 1.7.1, numpy 1.21.6,
scikit-learn 1.2.0, ...; PyYAML 5.4.1), in an x86-64 Python 3.8 environment run under
Rosetta on a MacBook Air M2, CPU only. Warning lines (PyYAML's `YAMLLoadWarning`,
matplotlib's non-GUI notice) are removed; nothing else is.

| File | What was run | ROC AUC on 2011: before / after OWAD / after retraining |
| --- | --- | --- |
| `notebook_saved_output.txt` | nothing: the output saved in the notebook at commit `b05b4f5` | 0.8074 / 0.8131 / 0.7897 |
| `retrain_10000_torch171.log` | `checks/check_saved_retraining.py 10000` (retraining cell only, 10,000 new rows) | - / - / 0.7889 |
| `retrain_20000_torch171.log` | `checks/check_saved_retraining.py 20000` (retraining cell only, 20,000 new rows) | - / - / 0.8449 |
| `notebook_b05b4f5_torch171.log` | the whole notebook, upstream code at `b05b4f5`, with `checks/run_notebook.py` | 0.8058 / 0.8137 / 0.8449 |
| `notebook_dc1ffb1_torch171.log` | the whole notebook, upstream code as of 16 January 2023 (`dc1ffb1`) | 0.8058 / 0.8119 / 0.8449 |

How to read them:

* With 10,000 new rows the retraining cell reproduces the saved output: first-epoch loss
  0.0135971373 against 0.0135971410 saved, threshold 0.11795107 against 0.11793978. With
  20,000 rows, what the notebook's code says, it does not (0.0134324078 in the first epoch).
* The retraining-only runs skip the initial detector's training, because the retraining
  cell re-seeds every generator first. The 20,000-row run gives exactly the numbers of the
  retraining cell in the whole-notebook run, digit for digit, which checks that shortcut.
* Before adaptation and after OWAD the runs differ from the saved output by up to 0.002.
  The initial training drifts slightly on different hardware, and the explainer draws its
  starting masks on the GPU when there is one; the authors' run most likely used one
  (METHODS, section 7.1).

To repeat a run: build the environment described in METHODS, section 7.1, then, from the
repository root, `<python> checks/check_saved_retraining.py 10000`. For a whole notebook,
from upstream's `demo` folder: `MPLBACKEND=Agg <python> <repository>/checks/run_notebook.py NIDS_KitNET_Kyoto.ipynb`.
