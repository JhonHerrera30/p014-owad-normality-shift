# Reproducing OWAD on Kyoto 2006+: retraining vs OWAD, and OWAD's adaptation step

Reproduction study of

> D. Han, Z. Wang, W. Chen, K. Wang, R. Yu, S. Wang, H. Zhang, Z. Wang, M. Jin, J. Yang, X. Shi, X. Yin.
> **Anomaly Detection in the Open World: Normality Shift Detection, Explanation, and Adaptation.**
> NDSS 2023. DOI [10.14722/ndss.2023.24830](https://doi.org/10.14722/ndss.2023.24830).

**Original code: [github.com/dongtsi/OWAD](https://github.com/dongtsi/OWAD)**, used at commit
[`b05b4f5`](https://github.com/dongtsi/OWAD/tree/b05b4f52f9f13e03862f5fc7233c0bfd923dd175). This
repository holds our experiment scripts and every change we apply to the authors' code; the
authors' code itself is not copied here, `setup.sh` fetches it.

Carried out for the course *AI and Cybersecurity* (University of Luxembourg, winter 2026/27), project P014.

## What OWAD is

OWAD keeps a zero-positive anomaly detector (trained on normal data only) useful when *normal*
behaviour changes. It calibrates the detector's outputs, tests for a shift, picks a few new samples
worth labelling, and fine-tunes the detector with a penalty that keeps the parameters that matter
for still-valid old behaviour close to their old values.

## Questions

Scope agreed with the course's staff contact for this project (8 December 2026), on the
network-intrusion case (Kyoto 2006+ honeypot traffic, 2007 -> 2011):

1. **Does retraining's advantage over OWAD hold across seeds?** The authors' Kyoto notebook states
   that retraining "actually has a negative effect": its saved output gives a ROC AUC on 2011 of
   0.807 before adaptation, 0.813 after OWAD and 0.790 after plain retraining. Run unmodified on our
   machine with the same default seed, it gives 0.807, 0.815 and 0.844: retraining ahead. The saved
   0.790 turned out to come from an earlier version of the notebook, which gave retraining 10,000 new
   rows instead of 20,000. (E1: the notebook's protocol over 21 seeds. E1b: the same at 10,000.
   E2: the paper's own protocol, 5 seeds x 5 label budgets.)
2. **Extension: the two differences between the paper and the released code in OWAD's adaptation
   step**, the anchor term of its weight-consolidation penalty and its parameter-importance
   weighting. Documented in [`docs/METHODS.md`](docs/METHODS.md#51-the-two-differences-in-the-adaptation-step),
   and tested for their effect on the result (E2 variants, E2b, `checks/`).
3. **Optional: the BGL log-anomaly demo** (E4).

Checked along the way: OWAD's shift test and the role of calibration in it (E3, E3b).

## Findings

All numbers are ROC AUC unless stated. "Change" = a method minus the unadapted detector of the same
seed. Tables: [`results/summary.md`](results/summary.md); plots: `figures/`.

### 1. Retraining vs OWAD across seeds

**No. At the notebook's budget of 20,000 the two methods tie over 21 seeds, and the seed's starting
detector decides the winner. At 10,000, the budget behind the notebook's saved retraining result,
OWAD wins in 20 of the 21.**

* **A tie.** Under the notebook's own protocol (seeds 42 and 0-19), retraining beats OWAD in 11
  seeds and loses in 10. The mean difference (retraining minus OWAD) is +0.0005, 95% CI -0.010 to
  +0.011, Wilcoxon signed-rank p = 0.84.
* **Decided by the starting detector.** Retraining trains a fresh detector on 70,000 rows, which
  lands near 0.855 whatever the seed (sd 0.008). OWAD fine-tunes the seed's own detector and stays
  close to where it started (sd 0.025). So the difference falls as the seed's unadapted AUC rises
  (Spearman ρ = -0.80, p < 0.0001): retraining wins all 7 seeds with the weakest start and none of
  the 8 with the strongest. Seed 42 is the third-weakest start of the 21 (0.807), hence retraining's
  lead in our run of the notebook (`figures/fig1_e1_notebook_protocol.png`).
* **Not an artefact of the notebook's evaluation**, which scores on the whole 2011 file, including
  the rows both methods were updated on. On the 300,000 rows neither used, the same method wins in
  all 21 seeds, and the largest change in any seed's difference is 0.0002.
* **No forgetting, no reliable gain.** On unseen 2007 rows both methods improve on the unadapted
  detector (OWAD +0.013, retraining +0.012; tied, p = 0.34). On 2011 each ends above it in only 10
  of the 21 seeds.
* **The notebook's saved 0.790 is left over from an earlier run.** Its retraining cell was last run
  when the notebook gave retraining 10,000 new rows; the authors then raised the budget to 20,000
  and re-ran the cells above it, but not that one. With upstream's exact library versions,
  retraining on 10,000 rows reproduces the saved output (0.7889 against 0.7897) and on 20,000 gives
  0.845, as here ([`docs/METHODS.md` 7.1](docs/METHODS.md#71-the-notebooks-saved-output-explained);
  logs in `results/notebook_check/`).
* **At 10,000 the notebook's verdict holds** (E1b, `figures/fig1b_e1b_notebook_10k.png`).
  Retraining loses to OWAD in 20 of the 21 seeds (mean -0.021, 95% CI -0.028 to -0.014, Wilcoxon
  p < 0.0001; the same on held-out rows) and ends below the unadapted detector in 19, by 0.020 on
  average. OWAD stays level with it (above in 9 of 21, mean +0.0006). Going from 10,000 to 20,000
  new rows lifts retraining by 0.023 (in 19 of 21 seeds) and OWAD by 0.002 (in all 21): where
  retraining stands depends on how much new data it gets.
* **Under the paper's protocol** (E2: anomalies in the new data, equal label budgets, a held-out
  test half), OWAD ranks above retraining: above random-sampling retraining in 19 of 25 seed-budget
  pairs, above uncertainty sampling in 24. But its gain over the unadapted detector (+0.004 to
  +0.006) matches that of fine-tuning on old 2007 rows alone (+0.005, no 2011 data, no labels): on
  this setup it is explained by more training of an under-trained detector, not by adaptation.

So retraining's advantage in our run of the notebook comes from its seed's weak starting detector
and from the 20,000 new rows the notebook's code gives it; with the 10,000 behind its saved result,
retraining loses, as the authors wrote. Neither method reliably beats doing nothing on this
protocol. Under a fair protocol OWAD ranks first, but by no more than extra training on old data gives.

### 2. The two differences in the adaptation step

Both are in `ShiftHunter._adapter_tab`, documented with the code lines in
[`docs/METHODS.md`, section 5.1](docs/METHODS.md#51-the-two-differences-in-the-adaptation-step).

* **A, the anchor term.** The old parameters are stored with `p.clone()` without `.detach()`, and
  the anchor factor is `init_thres = 1-1e5`, i.e. -99,999. The clone multiplies the penalty's
  gradient by (1 - `init_thres`), and the penalty is divided by its own value. As released it is
  therefore not an anchor: on the real detector its pull is 0.10 of the data term's (the
  reconstruction loss) and points slightly away from the old weights. With `init_thres = 1-1e-5`
  it points the right way but is 14,000 times weaker than the data term; only `.detach()` makes it
  work. Switching the penalty off, fixing `init_thres` or using Eq. 8 inside the released loop all
  give the same AUC, to within 0.0008 in every seed and budget.
* **B, the importance weighting (Eq. 8).** The released estimate takes the mask of the wrong
  sample (indexed by parameter tensor), never zeroes gradients between samples, squares nothing,
  and runs on the kept rows instead of the control set.
* **Effect, with a working anchor** (E2b: our copy of the loop with the anchor detached, 5 seeds x
  3 budgets). With A fixed, the penalty acts as designed: the larger λ3, the closer the model stays
  to the 2007 detector. But no λ3 improves on the released result (higher on 2011 in 12 of 45
  seed-budget-λ3 pairs), because on this shift fine-tuning forgets nothing to begin with: it raises
  the 2007 AUC by about 0.013. Swapping Eq. 8 for the released estimate moves the result by at most
  0.0023 AUC on 2011, and only along Eq. 8's own path: seed by seed, 33 of its 45 points lie within
  0.0007 AUC of that path and the other 12 beyond its λ3 = 1000 end. It acts like a different λ3.
  The two estimates rank the parameters almost alike (Spearman 0.97).

So difference A changes how the adaptation works but not the result, and difference B barely
matters even with A fixed.

### 3. BGL (optional)

The BGL demo's headline is an evaluation leak plus a seed artefact. Its default seed reproduces the
notebook's starting F1 to every digit (0.448), and OWAD lifts it to 0.80, but only on the rows OWAD
adapted on. On the held-out half of the treatment logs OWAD is equal or worse in all three seeds
(mean F1 0.751 against 0.803 unadapted), and on unseen control rows it forgets (0.252 against
0.386). With seeds 0 and 1 there is no starting drop at all: the unadapted model already scores 0.80.

### Beyond the scope

* **The shift is real and OWAD detects it.** On benign 2011 traffic the 2007 detector's false-alarm
  rate rises from 1.0% to 2.7%; OWAD's permutation test flags the shift in every seed (p = 0.001).
* **Calibration is not what makes detection work here.** Raw scores miss some shifts with
  upstream's test (10 of 80 in E3b), but with shared histogram bin edges they detect all of them
  (0 of 80 missed): the misses come from the test building each histogram on its own range.
* **One open point.** Comparing the 2007 training rows with other benign 2007 rows, the calibrated
  test wrongly reports a shift in 4 of 15 draws with 1,000 treatment rows (none with 10,000 or
  50,000; raw scores, none), and shared bin edges do not remove it. We have not found the cause.
* **OWAD's row selection hurts.** The explainer discards 45-47% of the 2007 control rows; retraining
  on what it keeps loses up to 0.08 on 2011 and about 0.3 on 2007 (the paper's Table V reports a
  gain). It also spends 36-44% of its labels on attacks, against 25% for random picking.

**Limits:** one shift (2007 -> 2011), the demo's single autoencoder (not KitNET), no CADE /
TRANSCENDENT / UNLEARN, simulated labels; E2 and E2b use 5 seeds. See `docs/METHODS.md`.

## Changes to the authors' code

None of the authors' files is edited. Every change is applied from `src/owadrepro/`, and each one is
listed, with the reason, in [`docs/METHODS.md`, section 6](docs/METHODS.md#6-changes-to-the-authors-code):

* `compat.py`: puts upstream's folders on `sys.path`, gives its loader-less `yaml.load` the
  `SafeLoader` (the call fails on the PyYAML 6.0 that upstream itself pins), silences per-epoch prints.
* `detector.py`: the same anomaly score as upstream's `AE.test`, computed in batches (memory).
* `owad.py`: the adapter variants of E2 (each one argument of upstream's own adapter),
  `released_importance` (upstream's importance estimate, obtained unchanged), and `adapt_paper`, a
  re-implementation of upstream's adaptation loop with the two differences fixed as the paper
  describes (detached anchor, Eq. 7 penalty, Eq. 8 importance). With the penalty weight at 0 it
  reproduces upstream's "regulariser off" result exactly.

## How to reproduce

Requires git, [uv](https://docs.astral.sh/uv/) and about 4 GB of free RAM. CPU only is fine.

```bash
./setup.sh        # Python 3.10 environment + the authors' code at commit b05b4f5 in third_party/OWAD
./run_all.sh      # all checks and experiments, then the figures (about 5 hours on a MacBook Air M2)
```

The result files are included, so the figures and tables can be rebuilt without re-running
anything: `.venv/bin/python experiments/make_figures.py`. Each experiment appends one JSON line per
run to `results/*.jsonl` and skips runs already recorded, so it resumes after an interruption; to
re-run an experiment from scratch, delete its file. To use an existing checkout of the authors'
code, set `OWAD_DIR=/path/to/OWAD`.

| Question | Script | Output | Figures | Time (M2) |
| --- | --- | --- | --- | --- |
| checks | `checks/sanity.py`, `checks/check_regulariser.py` | printed | | seconds |
| 2 | `checks/check_penalty_strength.py` | `results/check_penalty_strength.json` | | 2 min |
| 1 | `experiments/e1_notebook_protocol.py` | `results/e1_notebook_protocol.jsonl` | `fig1` | 70 min |
| 1 | `experiments/e1b_notebook_10k.py` | `results/e1b_notebook_10k.jsonl` | `fig1b` | 70 min |
| 1 | `checks/check_saved_retraining.py` (optional, not in `run_all.sh`: needs upstream's pinned versions, [`docs/METHODS.md` 7.1](docs/METHODS.md#71-the-notebooks-saved-output-explained)) | printed; logs in `results/notebook_check/` | | 2 min |
| 1, 2 | `experiments/e2_label_budget.py` | `results/e2_label_budget.jsonl` | `fig2`-`fig5` | 40 min |
| 2 | `experiments/e2b_paper_adapter.py` | `results/e2b_paper_adapter.jsonl` | `fig4c`, `fig4d` | 30 min |
| 3 | `experiments/e4_bgl_notebook.py` | `results/e4_bgl_notebook.jsonl` | `fig7` | 40 min |
| extra | `experiments/e3_shift_detection.py`, `e3b_fixed_bins.py` | `results/e3*.jsonl` | `fig0`, `fig6` | 50 min |

Runs are deterministic for a given seed on the same machine: re-running E1 reproduced an earlier run
of the same five seeds to the last digit (all 95 recorded values identical).

**Dependencies.** Upstream's pins are kept except torch (1.7.1 -> 1.13.1), scipy (1.7.1 -> 1.9.3)
and matplotlib (3.4.3 -> 3.7.5), whose old versions have no Apple Silicon builds for Python 3.10.
With upstream's exact versions (an x86-64 Python 3.8 environment, see
[`docs/METHODS.md` 7.1](docs/METHODS.md#71-the-notebooks-saved-output-explained)) the notebook gives
the same AUCs as here to within 0.002 (`results/notebook_check/`).

## Repository layout

```text
src/owadrepro/      library: data loading and splits, detector, metrics,
                    OWAD wrapper, its variants and the re-implemented adapter, baselines, result log
experiments/        e1_notebook_protocol.py, e1b_notebook_10k.py, e2_label_budget.py,
                    e2b_paper_adapter.py, e3_shift_detection.py, e3b_fixed_bins.py,
                    e4_bgl_notebook.py, make_figures.py
checks/             sanity.py (helpers agree with upstream; the split is sound),
                    check_regulariser.py (the clone/detach effect on a toy network),
                    check_penalty_strength.py (the released penalty on the real detector,
                    and the two importance estimates compared),
                    check_saved_retraining.py and run_notebook.py (where the notebook's
                    saved retraining result comes from)
results/            one JSON line per run (*.jsonl), tables/, summary.md,
                    notebook_check/ (logs of the notebook runs with upstream's versions)
figures/            all plots (PNG)
docs/METHODS.md     protocol, the two differences, all differences, changes to the authors' code
third_party/OWAD    the authors' code (fetched by setup.sh, not committed)
```

## Use of AI

This project was done with the help of an AI assistant.

* **My part.** I agreed the questions and the scope with the course's staff
  contact, decided what was in and out of scope, and studied the results to
  present them.
* **The assistant's part.** Under my direction, it wrote the code in `src/`,
  `experiments/` and `checks/`, ran the experiments and the analysis, and
  drafted this README and `docs/METHODS.md`. 
* **How to check it.** Every number in this README comes from the scripts in
  this repository and is regenerated by the steps in
  [How to reproduce](#how-to-reproduce).

I am responsible for the content of this repository.

## Licence

The authors' OWAD code is MIT-licensed; it is not redistributed here but fetched by `setup.sh`.
