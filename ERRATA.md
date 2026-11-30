# Errata — *Uncertainty Quantification in Deep Neural Networks*

M.S. thesis, Carol Eunice Gudumotu, California State University, Long Beach, May 2024.

**Status: Approved by Carol Eunice Gudumotu, 2026-11-30.** Items E-1 to E-8 were verified against
the original notebooks and the thesis PDF on 2026-09-30, and E-9 on 2026-11-30. The corrected
numbers come from the seeded reproduction in reproduce/ (run 2026-11-07,
`reproduce/output/comparison.md`) and were recomputed with separate code by
`reproduce/check_independent.py`.

---

## Summary

The thesis's headline result is that the deep operator neural network (DONN) captures 89.05% of
test points inside its "95%" band, far above the other four models (Table 32; also the abstract,
p. ii, and the conclusion, p. 51). That result comes from an error in how the DONN's total
predictive standard deviation is computed (Figure 16, p. 24), not from the architecture. Corrected
value: 64.50% (mean of 10 seeded runs; E-1, rung 2). Under the same corrected computation, the
Simple NN covers 60.85% and the deep ensemble 62.45% (E-2). Related problems in the comparison and
the data are listed below with their regenerated numbers.

This errata does not claim that any of the five architectures is worse than published. It states
that the published evidence does not support the published ranking. The corrected numbers state
what the evidence does support.

---

## E-1 The DONN's total predictive standard deviation (headline) · M1

**Where:** Figure 16 (p. 24); `Refactor_donn.ipynb`, code cell 9 (0-based index), function
`plot_with_confidence_interval`.

**Published:**

```python
stds = torch.stack(mus).std(axis=0).detach().numpy()**(1/2) + \
       torch.stack(vars).mean(axis=0).detach().numpy()**(1/2)
```

that is, σ = √std(μ) + √mean(σ²), over 50 stochastic passes.

**Correct** (law of total variance; uqcalibrate MISSION MATH-1): σ = √( var(μ) + mean(σ²) ).

**Two independent defects:**
1. A square root applied to a standard deviation. `std` already took one; the result has the
   units of √y (if y is in dollars, √dollars), which cannot be added to a quantity in dollars.
2. Standard deviations added instead of variances. Independent spreads combine like the sides of
   a right triangle: √(a² + b²), not a + b.

**Effect:** bands inflated by about 1.6× on average. On the full test set the mean width of the
band falls from 1.113 to 0.700 when σ is corrected (rungs 1 → 2), a ratio of 1.51× to 1.65× across
the 10 runs.

**Affected:** Tables 2, 7, 12, 17, 22, 27 and 32; Figures 28b, 29b, 30b; abstract; conclusion.

**Correction ladder.** Each rung changes exactly one thing, so each change's effect is visible.

| Rung | Change | Coverage, full test | In range | Out of range | 95% width | NLL |
|---|---|---|---|---|---|---|
| 0 | Published (Table 32) | 89.05 | 85.42 | 97.00 | not reported | not reported in this form |
| 1 | Published code, re-run with seeds | 89.45 ± 1.23 | 85.93 ± 1.75 | 96.83 ± 2.54 | 1.113 | 0.315 ± 0.030 |
| 2 | + σ by the law of total variance | 64.50 ± 3.40 | 67.36 ± 1.07 | 62.50 ± 5.40 | 0.700 | 1.522 ± 0.218 |
| 3 | + "95%" band = ±1.96σ (was ±2σ) | 63.65 ± 3.22 | 66.43 ± 0.95 | 60.83 ± 5.62 | 0.686 | 1.522 ± 0.218 |
| 4 | + test noise from the training law, independent stream (E-3) | 87.55 ± 1.26 | 94.86 ± 1.54 | 69.83 ± 4.41 | 0.686 | 0.292 ± 0.222 |

Coverage and NLL are the mean ± standard deviation over 10 seeded runs; the width is the mean width
of the band on the full test set (`reproduce/output/comparison.md`). Rung 0 is Table 32 as printed.
comparison.md recomputes the published means from the per-run values, which gives 85.43 (DONN, in
range) and 65.93 / 48.00 (Simple NN) instead of the printed 85.42 and 65.92 / 47.99, a rounding difference.

Rung 4 is scored on one draw of the corrected test set (seed 1). On 20 further draws (seeds 2 to 21,
same trained models) the DONN covers 92.5% inside the training range on average (89.4 to 96.9),
73.3% outside it (69.2 to 79.3) and 86.0% of the full test set (83.5 to 89.4), computed by
`reproduce/check_independent.py`. Inside the training range it stays near its stated 95%; outside
it falls short of 95% on every draw.

For comparison, the Simple NN (Tables 1 and 32): 63.45 / 65.92 / 47.99 as published, 60.85 / 67.50 /
52.83 re-run with seeds. It was computed on the same data with the same ±2σ bands, so rung 2 against
the Simple NN is a like-for-like comparison.

## E-2 Five models, five different uncertainty definitions (Table 32) · M2

Table 32 puts five quantities in one column:

| Model | σ as computed | Notebook cell |
|---|---|---|
| SNN | √var (noise only; a single network has no model spread) | `Refactor_snn` 9 |
| DONN | √std(μ) + √mean(var) (E-1) | `Refactor_donn` 9 |
| DENN | √std(μ): noise variances are collected but never used, plus the extra square root | `Refactor_denn` 10 |
| BNN | spread of sampled predictions only; no noise term | `Refactor_bnn` 11 |
| MCDO | spread of sampled predictions only; no noise term | `Refactor_mcdnn` 10 |

Only the DONN's band contains both a noise term and a model-spread term, so it wins the coverage
column by construction. BNN and MCDO are epistemic-only; under MISSION MODEL-3 they are reported
separately, not ranked against the others.

**Corrected Table 32.** σ by the law of total variance for every model, band still ±2σ, the same
test sets as the thesis (rung 2), so each change is like for like. Coverage in percent, published →
corrected, the corrected value as mean ± standard deviation over 10 seeded runs:

| Model | Full test set | In range | Out of range |
|---|---|---|---|
| SNN | 63.45 → 60.85 ± 4.87 | 65.92 → 67.50 ± 2.84 | 47.99 → 52.83 ± 4.97 |
| DONN | 89.05 → 64.50 ± 3.40 | 85.42 → 67.36 ± 1.07 | 97.0 → 62.50 ± 5.40 |
| DENN | 59.7 → 62.45 ± 4.80 | 36.21 → 68.21 ± 2.84 | 88.16 → 57.33 ± 6.05 |

Epistemic only (no noise term; reported, not ranked, MODEL-3):

| Model | Full test set | In range | Out of range |
|---|---|---|---|
| BNN | 13.3 → 14.95 ± 2.05 | 8.57 → 8.14 ± 1.13 | 21.16 → 24.67 ± 5.87 |
| MCDO | 52.15 → 50.10 ± 4.30 | 41.35 → 42.07 ± 1.48 | 72.49 → 67.00 ± 10.02 |

Only the DONN and DENN formulas were wrong. For the BNN and MC dropout the corrected σ divides the
spread of the samples by S instead of S − 1 (MATH-1a), about 1% narrower for MC dropout's 50
samples and 0.1% for the BNN's 500. MC dropout moves from 50.70 (re-run) to 50.10; the BNN does not
move (14.95).

## E-3 Test noise differs from training noise (Tables 1–33) · M2; DONN in M1 (rung 4)

`sample_dataset` computes the noise standard deviation from its range arguments,
|(|start| + |end|)/2 − |x|| / 16 (`Refactor_donn` cell 3, same in all five notebooks). The test set,
`sample_dataset(-10, 10, 200)` (cell 4), therefore has larger noise than training (range −7 to 7)
at every shared x. Both sets use `random_state=0`, so the test noise is the training noise stream
rescaled. The "in-training-distribution" subset is not drawn from the training distribution.

## E-4 "95%" bands were ±2σ (all coverage tables) · M2; DONN in M1 (rung 3)

All five notebooks build the band as μ ± 2σ, which is a 95.45% band. A 95% band is μ ± 1.96σ.

## E-5 The Ishigami experiment (Table 34; Figures 10–12, 17, 18, 31) · M2

**As printed:** the generator in Figure 17 sorts x1, x2 and x3 separately
(`np.sort(np.random.uniform(...))`, p. 25). Sorting makes the three inputs perfectly rank-correlated,
so the "three-input" experiment is effectively one-dimensional.

**Provenance (see below):** the notebook that produced Table 34 and Figures 10, 17 and 18 is not
among the surviving files, and the surviving Ishigami notebooks run a different experiment.

**Correction: withdrawn.** The Ishigami experiment cannot be reproduced, so Table 34 and Figures
10–12, 17, 18 and 31 are withdrawn, and this erratum gives no corrected values for them. A corrected
Ishigami benchmark may follow as uqcalibrate work (MISSION DATA-4); it would be a new experiment,
not a correction of Table 34.

## E-6 Claims in the abstract and conclusion · M2

- *"a pioneering deep learning-based framework termed Bayesian deep operator neural networks"*
  (abstract): the DONN code contains no prior, posterior, variational or KL component.
- *"surpasses existing models"* (abstract) and *"state-of-the-art deep operator neural network
  model was able to capture and estimate aleatoric and epistemic uncertainty"* (conclusion):
  superseded by E-1 to E-5.

**Replacement wording.** Each passage as published, then as corrected:

1. Abstract, p. ii. *"In this research endeavor, we introduce a pioneering deep learning-based
   framework termed Bayesian deep operator neural networks, specifically designed to estimate both
   aleatoric and epistemic uncertainties, accounting for both model uncertainty and input noise."*
   Corrected: In this research, we study a deep operator neural network with a random input to its
   trunk and a predicted noise variance, designed to estimate both aleatoric and epistemic
   uncertainty, and compare it with four established methods.
2. Abstract, p. ii. *"Through extensive experimentation, our findings demonstrate that this
   framework surpasses existing models by exhibiting superior performance in different criteria
   such as robustness, accuracy, and reliable uncertainty quantification."* Corrected: With every
   model's uncertainty computed the same way, the deep operator network performs comparably to a
   simple mean–variance network and a deep ensemble, placing 64.5% of test points inside a nominal
   95% band against 60.9% and 62.5% (corrected Table 32, E-2), with similar test error (E-7).
3. Conclusion, p. 51. *"Our state-of-the-art deep operator neural network model was able to
   capture and estimate aleatoric and epistemic uncertainty. Deep operator neural networks
   exhibited promising results in uncertainty quantification, showcasing their potential for
   real-world applications as illustrated in Table 32."* Corrected: Our deep operator neural
   network captures aleatoric uncertainty well inside the training range, but its epistemic
   uncertainty stays negligible outside it, so it is overconfident there. With test noise drawn
   like the training noise, 94.9% of test points fall inside its 95% band within the training range
   and 69.8% outside it (E-1, rung 4).

## E-7 Table 3 does not report a test error for MC dropout · M2

`Refactor_mcdnn` cell 11 appends the last *training* loss (`all_test_losses.append(loss.item())`)
where a test loss belongs, so Table 3's "MSE Testing" (0.08 ± 0.04) is not a test error. Tables 31
and 33 report 0.198 ± 0.034 for the same quantity. Corrected value: 0.169 ± 0.009, the mean squared
error of the averaged prediction on the full test set over 10 seeded runs
(`reproduce/output/runs.csv`). Computed the same way, the other four models score 0.151 ± 0.003
(SNN), 0.145 ± 0.003 (DONN), 0.147 ± 0.003 (BNN) and 0.151 ± 0.004 (DENN).

## E-8 Table 31 counts one ensemble member, not five · M2

Table 31 lists the deep ensemble at 3,902 parameters to support "we have ensured that the number of
parameters in the architecture is almost equal." `Refactor_denn` trains `num_models = 5` networks of
hidden size 60; one such network has 3,902 parameters, so the ensemble has 19,510.

## E-9 How losses and errors were recorded (Tables 1–31 and 33, loss and error rows)

Verified on 2026-11-30 in the training function of all five notebooks (`Refactor_donn` cell 10,
`Refactor_denn` cell 11, and the same function in the other three):

- The reported training loss, and the training MSE where one is reported, is the value of the last
  mini-batch of the last epoch, not an average over the training set.
- Test metrics are computed every tenth epoch, so the reported test loss and test MSE come from
  epoch 140 of 0–149, while coverage and the plots use the model after epoch 149. For MC dropout
  the reported test value is a training loss (E-7).
- The deep ensemble's test MSE is computed from the last member's prediction (`mu` after the loop
  over the five members), not from the ensemble's average.

None of these changes a coverage number. The corrected test errors in E-7 are computed from each
model's averaged prediction after the last epoch.

---

## Provenance of the published numbers (verified 2026-09-30)

| Model | Published tables | Saved notebook outputs | Source of the published numbers |
|---|---|---|---|
| SNN | 1, 6, 11, 16, 21, 26 | Match exactly: all three test sets, run by run | Notebook + PDF |
| DENN | 5, 10, 15, 20, 25, 30 | Match exactly: all three test sets, run by run | Notebook + PDF |
| BNN | 4, 9, 13, 19, 23, 29 | A later re-run (full-test mean 13.4; published 13.3) | PDF only |
| MCDO | 3, 8, 14, 18, 24, 28 | A later re-run (full-test mean 52.6; published 52.15) | PDF only |
| DONN | 2, 7, 12, 17, 22, 27 | Two runs of an interrupted re-run (90.0, 89.0) | PDF only |
| Ishigami DONN | 34 | No saved output matches (e.g. `donn_x1`: 86.9 / 70.2 / 100.0) | PDF only |
| All | 31, 32, 33 | Compiled by hand from the per-model tables; no notebook counts parameters (Table 31) | PDF only |

**The surviving Ishigami notebooks are a different experiment from the printed one.** All 10
unique notebooks (12 files) draw inputs without sorting, use a constant noise σ = 0.2 (the printed generator
uses 0.2·|f(x)|), train on ±π/2 (the thesis states ±2π/3), and use DONN hidden size 35 (Figure 18
shows 10). Figure 10's scatter shows the signature of sorted inputs: y is a thin curve in x1, which
these notebooks cannot produce. The three `Ishigami_refactor_donn_x2_old` copies are
byte-identical.

**No notebook seeds PyTorch**, so no published run can be replayed exactly. Reproductions are
statistical (MISSION REPRO-2).

---

## How to reproduce

One command, CPU only, fixed seeds (MISSION REPRO-1), run from the repository root:

```
uv sync --group reproduce
uv run python -m reproduce all
```

It takes about 25 minutes on a laptop CPU and rewrites `reproduce/output/`: `runs.csv`,
`summary.csv`, `comparison.md`, the saved predictive samples and the band plots. Then
`uv run python -m reproduce.check_independent` recomputes the numbers quoted here from the saved
samples with separate code. Details are in `reproduce/README.md`.
