# Methods

This document explains what is reproduced, how, every change made to the
authors' code, and every place where this repository departs from the paper or
from the released code.

Paper: D. Han et al., "Anomaly Detection in the Open World: Normality Shift
Detection, Explanation, and Adaptation", NDSS 2023, DOI 10.14722/ndss.2023.24830.
Original code: [github.com/dongtsi/OWAD](https://github.com/dongtsi/OWAD), used at
commit [`b05b4f5`](https://github.com/dongtsi/OWAD/tree/b05b4f52f9f13e03862f5fc7233c0bfd923dd175),
imported unmodified.

## 1. Scope

The scope was agreed with the course's staff contact for this project on
8 December 2026:

1. **Kyoto, and whether retraining's advantage holds across seeds.** The authors'
   Kyoto notebook states that retraining "actually has a negative effect" (its saved
   output: ROC AUC on 2011 of 0.807 before adaptation, 0.813 after OWAD, 0.790 after
   retraining). Run unmodified on our machine with the same default seed, it gives
   0.807, 0.815 and 0.844: retraining ahead. The saved 0.790 turned out to be left
   over from an earlier run in which retraining got 10,000 new rows instead of
   20,000 (section 7.1). E1 re-runs the notebook's protocol over 21 seeds, E1b the
   same at 10,000. E2 repeats the comparison under the paper's own protocol
   (held-out test data, equal label budgets).
2. **Extension: the two differences between the paper and the code in OWAD's
   adaptation step**, the anchor term of the weight-consolidation penalty and the
   parameter-importance weighting, documented in section 5.1 and tested for their
   effect on the result (E2 variants, E2b, `checks/`).
3. **BGL (log anomaly detection): optional.** Covered by a check of its demo
   notebook (E4).

Done along the way and reported separately: the behaviour of OWAD's shift test
and the role of calibration in it (E3, E3b).

The paper evaluates OWAD on three applications (network intrusion detection on
Kyoto 2006+, log anomaly detection on BGL, APT detection on LANL) plus a SCADA
deployment. The repository ships ready-made data for two of them: Kyoto (years
2007 and 2011 only) and BGL. The Kyoto study is the T0 -> T1 step of the paper's
NID experiment (2007 -> 2011), the first and one of the two sharpest shifts the
paper reports for Kyoto, with the single-adaptation comparison (paper Fig. 4a and
4d, Tables V and VI, NID columns). Not reproduced: the later Kyoto years 2012-2015
(not shipped), APT, SCADA, and the CADE / TRANSCENDENT / UNLEARN baselines (their
code is not in the repository; UNLEARN's and TRANSCENDENT's were obtained
privately by the authors).

## 2. Data

`third_party/OWAD/demo/data/{2007,2011}.npz`: 400,000 rows x 497 features each,
values 0-100, label 1 = anomaly. Checked properties (see `src/owadrepro/data.py`):

* 25% anomalies per year, stored as **one contiguous block at the end** of each
  file; the first 300,000 rows (299,999 for 2011) are benign.
* Features are min-max scaled with the statistics of the training rows only.

## 3. Detector

Upstream `admodels/AE.py`, unchanged: a fully connected autoencoder
497-372-248-124-49-124-248-372-497 with ReLU, Adam (lr 1e-5, weight decay 1e-6),
batch 1024, 10 epochs, trained on the first 50,000 benign rows of 2007. The
anomaly score is the per-row RMSE of the reconstruction; the decision threshold
is the 99th percentile of the training scores. Note: the paper names KitNET (an
ensemble of autoencoders) for this case; the released demo uses this single
autoencoder, so absolute numbers are not expected to match the paper's figures.

## 4. Experiments and checks

### E1 - retraining vs OWAD across seeds, the notebook's protocol (`experiments/e1_notebook_protocol.py`)

The notebook `demo/NIDS_KitNET_Kyoto.ipynb` re-run with its own protocol for 21
seeds: 42 (its default) and 0-19. Control = first 100,000 rows of 2007, treatment
= first 100,000 rows of 2011, OWAD as released with 20,000 labels, retraining = a
fresh detector on 2007[:50,000] + 2011[:20,000]. For each seed the three methods
share the same initial detector ("No update").

Each method is scored on three sets:

* the whole 2011 file, as the notebook does;
* the 2011 rows 100,000-399,999, which neither method used (199,999 benign rows,
  all 100,001 anomalies);
* the 2007 rows 100,000-399,999, which neither method used (forgetting).

The comparison is paired by seed: for each seed, retrain minus OWAD. Reported:
the number of seeds each method wins, the mean difference with a 95% t-interval,
a Wilcoxon signed-rank test, and the Spearman correlation between the difference
and the seed's No-update AUC (does the winner depend on how good the seed's
initial detector is?).

Two protocol problems of the notebook are kept on purpose, so the notebook's
numbers can be checked:

1. Because of the file order, its control and treatment sets contain **no
   anomaly**, so "labelling" never has anything to filter, and its retraining
   baseline gets 20,000 clean 2011 rows for free.
2. It **evaluates on rows it adapted on**: the 100,000 treatment rows are part of
   the 400,000-row 2011 evaluation set. The held-out 2011 set measures how much
   this matters.

### E1b - the notebook's original budget (`experiments/e1b_notebook_10k.py`)

E1 with the budget at 10,000 for both methods (OWAD's labels, retraining's new 2011
rows), everything else unchanged, for the same 21 seeds. 10,000 is the budget of
the notebook's first version, the run that produced its saved retraining output
(0.790) and its claim that retraining hurts (section 7.1). Each seed's starting
detector is the same as in E1, so the two experiments can be compared seed by seed.

### E2 - paper-style protocol across label budgets (`experiments/e2_label_budget.py`)

Following the paper's Section V-A2:

* T0 = 2007: the detector is trained on the first 50,000 benign rows; these rows
  are also OWAD's control set (the paper: "the initial control set is the
  training set @T0").
* T1 = 2011: per seed, a stratified 50/50 split into a validation half and a test
  half. The treatment set is 50,000 random validation rows (control:treatment =
  1:1, as in the paper), with their natural ~25% anomalies.
* Label budgets: 1, 5, 10, 20, 30% of the treatment set (500 to 15,000 labels).
  "Labelling" is simulated with the ground truth: labelled anomalies are
  discarded, labelled normal rows are used for adaptation.
* Evaluation: ROC AUC (and AP, TPR/FPR at the threshold) on the 2011 test half,
  never used for adaptation, and on the 350,000 rows of 2007 not used for
  training, to measure forgetting.
* Seeds 0-4. A seed fixes the split, the random choices and the network
  initialisation.

Methods, all with the same label budget:

| Name | What it does |
| --- | --- |
| No update | the T0 detector |
| Retrain, uncertainty sampling | label the rows whose score is closest to the threshold; retrain from scratch on the training rows + the new normal rows (the paper's "Retrain") |
| Retrain, random sampling | the same with randomly chosen rows to label |
| OWAD (as released) | upstream calibration, shift test, explainer and adapter |
| OWAD selection + retrain | OWAD's kept rows (explainer output), then retrain from scratch (paper Table V, "1 2 3 + Retraining") |
| OWAD, regulariser off | upstream adapter with `reg_wgt=0` |
| OWAD, anchor fixed | upstream adapter with `init_thres=1-1e-5` |
| OWAD, anchor fixed + Eq. 8 | as above, with parameter importance computed as Eq. 8 |
| Fine-tune on 2007 only | control: OWAD's adapter, as released, fed with the 2007 training rows only (no 2011 data, no labels), once per seed |

Why the last control: the T0 detector's AUC on 2011 varies with the seed by about
0.1, and its training loss is still falling after the 10 epochs upstream uses. If
extra training on old data alone raises the 2011 AUC, part of any "adaptation"
gain is just more training.

### E2b - the adaptation step with a working anchor (`experiments/e2b_paper_adapter.py`)

E2's adapter variants all run through upstream's training loop and turned out
identical to switching the penalty off; section 5.1 explains why. E2b runs the
adaptation with `owad.adapt_paper`: the same data, optimiser, learning rate,
epochs, batch size and data term as upstream, but with a detached anchor and the
Eq. 7 penalty (not divided by itself). Two importance estimates Omega are
compared, everything else equal:

* `eq8`: the paper's Eq. 8 (`owad.eq8_importance`);
* `released`: the weights the released code computes (`owad.released_importance`,
  obtained by running upstream's adapter with `steps=0`). Upstream applies them
  inside a norm, `||(p - anchor) * w||`, so the Omega they imply is `w ** 2`.

Both are scaled so their largest value is 1. lambda_3 in {10, 100, 1000}, budgets 1,
10 and 30%, the five E2 seeds and the same kept rows (checked: identical for both
estimates). lambda_3 = 0 at 10% is run as a check that the loop matches upstream's
"regulariser off" result.

Because Omega is scaled to a maximum of 1, lambda_3 is not on the paper's scale
(Appendix E recommends 1e-3 to 1e1 for its own, unscaled Omega). The sweep was
chosen so that the penalty has a visible effect: at lambda_3 = 10 it barely acts.

The importance comparison is read as a path (`fig4d`). As lambda_3 grows from 0,
the adapted model's change on 2011 (x) and on 2007 (y) moves back towards No
update along a curve. For each seed and budget, Eq. 8's points (lambda_3 = 0, 10,
100, 1000) define that curve. Each released-estimate point is then checked for
whether it lies on the curve, measured as its vertical distance from it, where the
curve covers its x.

### Checks (`checks/`)

* `sanity.py`: the helper code agrees with upstream (AUC computation, batched
  scoring) and the E2 split is stratified and disjoint.
* `check_regulariser.py`: upstream's penalty term rebuilt on a toy network; its
  gradient with and without `.detach()`, for three values of `init_thres`.
* `check_penalty_strength.py`: the released penalty on the real Kyoto detector
  (seed 0, 10% budget, after the released adaptation): its gradient relative to
  the data term's, and its direction, for four anchor settings. It also compares
  the two importance estimates for that selection: rank correlation, overlap of
  the top 1%, share of each parameter tensor. Writes
  `results/check_penalty_strength.json`.
* `check_saved_retraining.py`: re-runs the notebook's retraining cell with a chosen
  number of new 2011 rows, with upstream's own functions. With upstream's pinned
  library versions it reproduces the notebook's saved retraining output at 10,000
  rows (section 7.1). Not part of `run_all.sh`: it needs that separate environment
  to match to the digit.

### E4 - the BGL notebook (optional; `experiments/e4_bgl_notebook.py`)

The log-anomaly demo (DeepLog on BGL) re-run exactly for seeds 42, 0 and 1, plus
two evaluations the notebook does not have: the half of the treatment file never
used for adaptation (which holds 969 of its 980 anomalies) and the control rows
not used for training. The notebook's printed OWAD and retraining results come
from an older run than its printed starting point (section 7.2).

### E3 - shift detection (beyond the scope; `experiments/e3_shift_detection.py`)

Upstream `ShiftHunter.permu_test` (1,000 permutations, KL statistic) on four
cases, two shifted and two not, with calibrated (isotonic) and raw RMSE outputs,
K = 3, 5, 10, 20, 30 histogram bins and treatment sizes 1,000 / 10,000 / 50,000,
three random draws each.

### E3b - shared histogram edges (beyond the scope; `experiments/e3b_fixed_bins.py`)

The wrong verdicts of E3 re-run on identical random draws (10 per setting), each
with upstream's statistic and with the same statistic on shared bin edges, to
test whether the per-sample bins of difference 6 cause them.

## 5. Differences between the paper and the released code

### 5.1 The two differences in the adaptation step

The paper's adaptation (Section IV-C) fine-tunes the detector on the kept rows
with a weight-consolidation penalty:

```text
Eq. 7   L'(theta*) = L(theta*) + lambda_3 * sum_i Omega_i * (theta*_i - theta_i)^2
Eq. 8   Omega_i    = E over control samples x, with mask m, of  m * (d l(x) / d theta_i)^2
        l(x)       = squared L2 norm of the model's output
```

theta are the old parameters, theta* the new ones. A large Omega_i holds parameter
i near its old value; the mask m lets old samples that are no longer normal count
less. The released code (`moudles/shifthunter.py`, `ShiftHunter._adapter_tab`)
differs in both parts.

**Difference A: the anchor term** (rows 5 and 10 of the table in 5.2).

```python
init_thres = 1-1e5                                  # a default argument: 1 - 100,000 = -99,999
params_list.append(p.clone())                       # the "old" parameters, not detached
Regularization_Loss += torch.norm((p - init_params[i] * init_thres) * self.param_weight[i])
Loss = Distrib_Loss/Distrib_Loss.detach() + reg_wgt * Regularization_Loss/Regularization_Loss.detach()
```

Three things depart from Eq. 7. (1) `init_thres` is -99,999, so the penalty
measures the distance from -99,999 x the old weights, not from the old weights;
`1-1e-5` (0.99999) was probably meant. (2) `p.clone()` without `.detach()` keeps
the copy in the autograd graph: the gradient also flows into `p` through the
copy, so the penalty's gradient is multiplied by (1 - `init_thres`). (3) The
penalty is a norm divided by its own value, not a weighted squared distance with
a fixed weight.

What each setting gives inside the released loop. The factor comes from
`checks/check_regulariser.py` (a toy network). The net effect is measured by
`checks/check_penalty_strength.py` on the real detector: seed 0, 10% budget, at the
weights the released adaptation ends with, on one batch of 1,024 kept rows, with
upstream's own importance weights and `reg_wgt`. "Size" is the penalty's gradient
norm divided by the data term's. "Direction" is the cosine between the penalty's
gradient and (p - old): positive means a descent step pulls the weights back
towards their old values, as an anchor should.

| `init_thres` | Gradient factor from the clone | Size | Direction | Net effect |
| --- | --- | --- | --- | --- |
| 1 - 1e5 = -99,999 (released) | 100,000 | 0.10 | -0.16 | The factor is cancelled by the division by the penalty's own value, which is about 100,000 times larger too. What remains is not an anchor: it pulls towards -99,999 x the old weights, i.e. it shrinks the most important weights a little, and points slightly away from the old values |
| 1 - 1e-5 (the likely intent) | 0.00001 | 0.00007 | +0.50 | An anchor, but about 14,000 times weaker than the data term |
| 1 (a true anchor) | 0 | 0 | none | No gradient at all; at the first step the penalty is 0/0 |
| 1, with `.detach()` | 1 | 7.2 | +0.50 | A working anchor |

The cosine of a working anchor is 0.5 rather than 1 because the pull on each
parameter is weighted by its importance. The weights moved by only 0.12% of their
norm during the released adaptation, which is why a weak penalty leaves no trace
in the AUC.

So no value of `init_thres` makes the released loop anchor the parameters; only
`.detach()` does. Tests: E2 (`noreg`, `official`, `anchorfix`: the same AUC to within
0.0008 in every seed and budget), then E2b with a detached anchor.

**Difference B: the parameter-importance weighting** (row 4 of the table).

```python
X = self.calibrator.X_con                           # set to self.remain_X just before: the kept rows
M = (1-self.M_c).data.cpu().numpy()                  # one mask value per control sample
for i in range(len(X)):
    loss = torch.norm(self.model(X[i:i+1]), p=2)     # not squared
    loss.backward()                                  # gradients never zeroed: they accumulate
    W = [p.grad.clone() for p in self.model.parameters()]
    for j in range(len(W)):
        W[j] = W[j] * M[j]                           # mask of sample j, j = parameter-tensor index
```

Against Eq. 8: the mask is taken from sample number j, where j counts parameter
tensors (the autoencoder has 16, so only 16 mask values are ever used, those of
control samples 0, 10, ..., 150 after the stride of 10, whatever the sample);
gradients are never reset between samples, so each term is a running sum; the
gradient is not squared (and the norm not squared); and the estimate is computed
on the kept rows, not on the control set the masks belong to. Tests: E2 variant
`eq8` inside upstream's loop, then E2b compares the two estimates with a working
anchor.

How different the two estimates are (`checks/check_penalty_strength.py`, seed 0,
10% budget; Omega_released = w^2):

* They rank the 629,970 parameters almost alike: Spearman rank correlation 0.97,
  and 74% of the top 1% is the same for both.
* The 16 mask values upstream multiplies the tensors by range from 0.12 to 0.90.
  They are unrelated to the tensors, so they shift weight between tensors. The
  last layer's bias gets 22% of the total importance instead of 8%; its weights get
  22% instead of 40%.

So the four errors barely change which parameters count most. What they change
is how much each of the 16 tensors counts.

### 5.2 All differences found

Found by reading the code; the ones marked "tested" are measured.

| # | Where | Paper | Released code | Status |
| --- | --- | --- | --- | --- |
| 1 | `myutils.get_params` | n/a | `yaml.load(f)` without a Loader fails on PyYAML 6.0, the version upstream pins | worked around in `compat.py` |
| 2 | `configs.yml` | K = 5, M = 100, equal loss weights (Appendix E) | K = 10, M = 50, weights 5 : 10 : 1 | used as released |
| 3 | `explainer` accuracy term | KL divergence (Eq. 4) | sum of per-bin L2 distances | used as released |
| 4 | `_adapter_tab.get_params_weight` | Omega_i = mean of m * (d l / d theta_i)^2 over control samples (Eq. 8) | mask indexed by parameter number (`M[j]`), gradients never zeroed between samples, nothing squared, computed on the kept rows | tested (E2 `eq8`, E2b `released` vs `eq8`) |
| 5 | `_adapter_tab` | penalty Omega_i (theta* - theta)^2 (Eq. 7) | `init_thres = 1-1e5` = -99999, so the "anchor" is -99999 x the old weights | tested (E2 `noreg`, `anchorfix`) |
| 6 | `permu_test` | histograms H_K of the two samples | `np.histogram(x, K)` per sample: each histogram has its own bin edges | tested (E3b) |
| 7 | Eq. 6 (paper) | E[m log m + (1-m) log(1-m)] (negative entropy: minimising it pushes masks to 0.5) | the code minimises the entropy (the intended behaviour) | paper typo |
| 8 | `multi_metrics` | AUC | ROC integrated only over thresholds in [0, 1.5 x threshold] | both reported |
| 9 | notebook | treatment = validation set with anomalies, evaluation on a held-out test set | treatment all benign, evaluation includes the treatment rows | E1 vs E2 |
| 10 | `_adapter_tab` | the penalty anchors the parameters to their old values | old parameters stored with `p.clone()` without `.detach()`: the gradient also flows through the copy, which multiplies the penalty's gradient by (1 - `init_thres`): 100,000 as released (then cancelled by the self-division), 1e-5 for 1-1e-5, exactly 0 for a true anchor | measured (`checks/`); E2b runs the paper's version |
| 11 | Kyoto notebook, saved output | n/a | the retraining cell's output is from the notebook's first version (10,000 new rows); its code now uses 20,000 | explained (section 7.1); E1b runs 10,000 |
| 12 | BGL notebook, saved output | n/a | OWAD's and retraining's outputs are from a January 2023 run; the cells above them were re-run in October 2023 in another environment, so they start from a different model | explained (section 7.2); E4 does not rely on those two numbers |

## 6. Changes to the authors' code

No file of the authors' repository is edited: `setup.sh` clones it at the pinned
commit into `third_party/OWAD`, and every change is applied from this
repository's own code.

| Change | Where | Why |
| --- | --- | --- |
| Upstream folders put on `sys.path` | `src/owadrepro/compat.py` | upstream imports its modules by bare name (`import AE`) |
| Loader-less `yaml.load` given `SafeLoader` | `compat.py` | upstream's `yaml.load(f)` fails on the PyYAML 6.0 it pins (difference 1) |
| Per-epoch prints off, matplotlib `Agg` backend | `compat.py` | quiet logs, no plot windows |
| Scoring in batches of 50,000 rows | `src/owadrepro/detector.py` | same RMSE as `AE.test` without passing 400,000 rows at once; `checks/sanity.py` checks they agree |
| E2 adapter variants: `reg_wgt=0`, `init_thres=1-1e-5`, `param_weight` from Eq. 8 | `owad.adapt` | each variant is one argument of upstream's own `_adapter_tab` |
| Released importance obtained with `adapter(..., steps=0)` | `owad.released_importance` | upstream's estimate, reused unchanged |
| Adaptation loop re-implemented: detached anchor, Eq. 7 penalty, Eq. 8 (or released) importance | `owad.adapt_paper` | the `clone()` problem sits inside upstream's loop, so no argument can fix it; with lambda_3 = 0 the loop reproduces upstream's "regulariser off" AUC exactly |

What `adapt_paper` changes, written as a diff of upstream's loop (an
illustration: the patch is not applied, `adapt_paper` re-implements the loop):

```diff
-            init_thres = 1-1e5,
-                    params_list.append(p.clone())
+                    params_list.append(p.clone().detach())          # a fixed anchor
-            self.param_weight = get_params_weight(X[::fast_wgt_est], M[::fast_wgt_est])
+            self.param_weight = eq8_importance(model, X_con, 1 - M_c)  # Eq. 8, scaled to max 1
-                        Regularization_Loss += torch.norm((p-init_params[i]*init_thres)*self.param_weight[i])
+                        Regularization_Loss += (self.param_weight[i] * (p - init_params[i]) ** 2).sum()   # Eq. 7
-                Loss = Distrib_Loss/Distrib_Loss.detach() + reg_wgt * Regularization_Loss/Regularization_Loss.detach()
+                Loss = Distrib_Loss/Distrib_Loss.detach() + lambda_3 * Regularization_Loss
```

## 7. Reproducibility

* `./setup.sh` then `./run_all.sh`. Every experiment appends one JSON line per
  run to `results/*.jsonl` and skips what is already there, so an interrupted
  run resumes; delete a file to re-run its experiment from scratch.
  `experiments/make_figures.py` rebuilds every figure and table from the JSON
  lines.
* Runs are deterministic for a given seed on the same machine (CPU only): the
  21-seed E1 reproduced the 3 December run of the same five seeds exactly: all 95
  values recorded by both runs (AUC, average precision, TPR, FPR, threshold) are
  identical.
* Seed 42 of E1 matches our unmodified run of the notebook (10 November 2026) to
  within 0.0002 AUC; not to the last digit, since this pipeline is not
  byte-identical to the notebook's (for one, it loads the data as float32).
* Hardware used: MacBook Air M2, 8 GB RAM, CPU only (the code falls back to CPU
  when CUDA is absent).

### 7.1 The notebook's saved output, explained

The Kyoto notebook's saved output agrees with our runs to within 0.002 before
adaptation (0.807) and after OWAD (0.813), but has retraining at 0.790, while the
notebook as it stands gives 0.844 here and none of E1's 21 seeds goes below 0.843.
The cause is in the notebook's history, not in the libraries.

* **The retraining output is left over from an earlier run.** In upstream's first
  commit (`971ae67`, 12 January 2023) the notebook's budget `ohd_bgt` was 10,000
  (and its control and treatment sets 50,000 rows each). The retraining cell's
  code and saved output (epoch losses, threshold, AUC 0.7896543349807552, and the
  plot) are identical, character for character, in that commit and in `b05b4f5`.
  On 16 January 2023 (`dc1ffb1`) the authors set the budget to 20,000 and re-ran
  the cells up to OWAD, whose output changed (0.8268 to 0.8131), but not the
  retraining cell. The execution counts fit: 1 to 5 for the cells re-run, 7 for
  the retraining cell, a number left from the first session.
* **Checked with upstream's own library versions.** An x86-64 Python 3.8
  environment with upstream's pins (torch 1.7.1, numpy 1.21.6, pandas 1.3.4,
  scikit-learn 1.2.0, scipy 1.7.1, matplotlib 3.4.3, mlxtend 0.19.0, pwlf 2.0.5,
  sympy 1.9; PyYAML 5.4.1 instead of 6.0, see below), built with
  `uv venv --python cpython-3.8.20-macos-x86_64-none` and run under Rosetta on the
  same Mac. With torch 1.7.1 the notebook's initial training matches the saved
  output to 6 significant digits in the first epoch's loss (0.013858600 against
  0.013858606), where torch 1.13.1 differs by 0.5%: the same initial weights and
  batch order as the authors' run. Retraining on 10,000 new rows
  (`checks/check_saved_retraining.py 10000`) then reproduces the saved output:
  first-epoch loss 0.0135971373 against 0.0135971410, threshold 0.11795 against
  0.11794, AUC 0.7889 against 0.7897. With 20,000 rows, what the notebook's code
  does, the same environment gives 0.8449, and the whole notebook gives 0.806
  before adaptation, 0.814 after OWAD and 0.845 after retraining. The logs are in
  `results/notebook_check/`.
* So the saved output compares OWAD with 20,000 labels against retraining on
  10,000 new rows. The notebook's text relies on that comparison: the "negative
  effect" comment dates from the first version, and the note added under OWAD's
  result on 16 January reads "The improvment seems limited in this case. Please see
  the retraining below". E1b re-runs E1 with both at 10,000.

Three smaller points, none of which changes a result:

* **The authors did not run the pinned environment.** Their saved output shows
  PyYAML's `YAMLLoadWarning` for the loader-less `yaml.load`, which PyYAML 6.0
  (the pinned version) turns into an error, so it was PyYAML 5. The notebook's
  metadata records Python 3.7.11, on which the pinned scikit-learn 1.2.0 cannot be
  installed.
* **The authors most likely ran on a GPU.** The explainer draws its starting masks
  on the device the scores are on (`torch.empty_like(control_res)`, then
  `uniform_`, in `ShiftHunter.explainer`), so on a GPU they come from CUDA's random
  generator. Both of our CPU environments draw the same masks (50,145 control masks
  above 0.5 at step 0); the authors' run drew others (50,203). The initial weights
  and batch order, drawn on the CPU, match theirs (above). The small numerical
  drift in training (2.5e-4 of the loss by the last epoch) is consistent with
  different hardware too.
* **The explainer changed after the outputs were saved.** On 18 February 2023
  (`bc75e81`) the range of control outputs within which a treatment row counts as
  "normal" went from the 1st-99th to the 0.1st-99.9th percentile. Run with the
  code as of 16 January (`dc1ffb1`), the explainer's printout moves towards the
  saved one (treatment masks above 0.5 at step 0: 51,463, against 51,218 saved and
  50,101 with today's code; kept control rows 51,852, against 51,908 and 51,722),
  but its masks start from the CPU's random draw, so OWAD's result is matched only
  to within 0.002: 0.8119 with the January code, 0.8137 with today's, 0.8131 saved.

### 7.2 The BGL notebook's saved output

The log demo (`demo/LogAD_LSTM_BGL.ipynb`) prints F1 0.448 on the treatment file
before adaptation, 0.785 after OWAD and 0.441 after retraining. E4's seed 42
reproduces the first to every digit (0.44805689611379224) but gives 0.800 and
0.611. The notebook's history shows that its output mixes two runs.

* On 7 October 2023 (`f8bb37c`, which added smoothing to the shift test's
  histograms and raised its threshold from 0.01 to 0.05) the authors re-ran the
  cells that train DeepLog, test it and run the shift test. Their training losses
  differ from the January ones from the first epoch (3.1407 against 3.1481), and
  the notebook's metadata moves from Python 3.7.11 to 3.7.12: another environment.
* The cells that explain and adapt, test OWAD and retrain were not re-run. Their
  outputs and execution counts (8, 9 and 20) are identical to those saved on
  16 January 2023 (`dc1ffb1`), while the shift-test cell above them now carries
  count 71. So the printed 0.785 and 0.441 come from the January run, whose
  starting model scored 0.446 on the treatment file, not the 0.448 printed above
  them.

E4's seed 42 reproduces the October run's starting point, so its OWAD and
retraining results cannot be expected to match outputs that start from another
model. None of E4's findings rests on those two printed numbers.
