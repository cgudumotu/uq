# Deviations of the port from the notebooks (MISSION REPRO-4)

The files under `reproduce/` port the five sine-benchmark notebooks (`legacy/notebooks/`) cell by
cell. Everything that can change a published number is kept as written: the data generator and its
`random_state=0`, the evenly spaced x grid, the range-dependent test noise, the in/out-of-range
masks, batch size 16 with shuffled loaders (test loaders too), the architectures and hidden sizes,
the losses, Adam at 0.001, 150 epochs, evaluation every tenth epoch, the sigma formulas, the ±2σ
bands and the inclusive count. The deviations, each with its reason:

| # | Deviation | Where | Reason | Effect on numbers |
|---|---|---|---|---|
| 1 | `torch.manual_seed(seed)` and a seeded `torch.Generator` for the loaders; one seed per run (`seed_base + 10 × test-set index + run`). | `run_all.train_one` | No notebook seeds PyTorch, so no published run can be replayed (REPRO-2). Seeds make this reproduction replayable. | Picks which random draws happen; the distribution of results is unchanged. |
| 2 | The last cell of `Refactor_donn.ipynb` (the 10-run loop) does not parse as saved: an assignment breaks after `=`. The port rewrites that loop as `run_all.run`. | `run_all` | The cell cannot be executed as saved (verified 2026-09-30); its structure, three test sets × 10 fresh trainings, is kept exactly. | None. |
| 3 | Plots are not drawn inside the training and scoring functions; `plot_bands.py` draws them from saved samples. | `thesis_train`, `thesis_predict`, `sigma` | The notebooks' `plot_with_confidence_interval` mixes computing with drawing; the port separates them so the numbers can be tested. | None: plotting never changed a number. |
| 4 | `Refactor_bnn.ipynb` cell 9 prints the hidden activations on every forward pass (`print(x_)`); the port drops the print. | `thesis_models.make_bayesian_network` | Printing changes no value and would write thousands of tensors to the log. | None. |
| 5 | Trained models are not pickled; the predictive samples each number was scored from are saved instead (`output/samples/*.npz`). | `run_all` | The samples are what the erratum's numbers depend on; pickled models are large and version-bound. | None. |
| 6 | The notebooks' metrics come back as plain floats instead of tensors with gradient history. | `thesis_train.TrainingRecord` | The notebooks called `.item()` on them one cell later anyway. | None. |
| 7 | Everything runs on the CPU; the notebooks moved to CUDA when Colab offered it. | `thesis_train` | Reproducibility across machines (REPRO-1). | Floating-point round-off differs between devices; the published runs were not replayable in any case. |
| 8 | The published sigma formulas are applied to the samples with NumPy (`np.std(..., ddof=1)`) instead of `torch.std`. | `sigma.published_sigma` | One scoring path for every rung. Both divide by S − 1. | Round-off only (float64 instead of float32). |
| 9 | The published computation and the corrected computation share the data, model, training and prediction code and differ only in `sigma.py` and the band's z. | all of `reproduce/` | So that each rung of the correction ladder changes exactly one thing and is scored on the same trained models and the same predictive samples (ADR-0006). MISSION REPRO-3 speaks of a `reproduce/published/` folder; the published formulas live in `reproduce/sigma.py` instead, still outside `src/`. | None. |
| 10 | The deep ensemble's test-time `optimizers[i].step()` (no gradients) is kept. | `thesis_train.train_deep_ensemble` | Faithful copy; Adam skips parameters whose gradient is `None`, so it changes nothing. | None. |
| 11 | MC dropout's "test loss" is kept as the notebook computed it: the last training-batch loss (ERRATA.md E-7). | `thesis_train.train_mc_dropout` | Faithful copy; the value is reported as `test_loss_notebook`, never as a corrected test error. | None on coverage. |
| 12 | Rung 4 scores the trained DONN on a corrected test set: the same 200-point grid, noise from the training law `|7 − |x|| / 16` (DATA-3, P-05), drawn with `random_state=1`. | `thesis_data.corrected_test_dataset` | ERRATA.md E-3; one new draw, its own stream. | This rung only. |

Not deviations, but worth knowing: the models are never switched to evaluation mode, in the port as
in the notebooks, so dropout and the DONN's input noise stay active when predicting; `total_std`
divides the disagreement term by S where `torch.std` divides by S − 1 (MATH-1a), a factor of
√(50/49) ≈ 1.01 on the DONN's epistemic part at rung 2.
