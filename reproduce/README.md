# reproduce/: the thesis notebooks, re-run with seeds, published and corrected

This folder regenerates the numbers in `ERRATA.md`. It is not part of the installable package
(`src/uqcalibrate/` never imports it, MISSION API-5 and REPRO-3); it imports the package for the
corrected computation, so the erratum and the package compute σ the same way.

## Run it

```bash
uv sync --group reproduce                  # PyTorch (CPU), SciPy, pandas, matplotlib, nbformat, blitz
uv run python -m reproduce all             # about 25 minutes on a laptop CPU; writes reproduce/output/
uv run python -m reproduce all --models donn --runs 2   # a two-minute look
```

`all` = `run` (train and score) + `compare` (the tables) + `plot` (the figures). Every run is
seeded (`seed_base + 10 × test-set index + run`), so the whole thing replays bit for bit on the
same software versions; `output/environment.json` records those versions and the hashes of the
source files that produced the output.

The checks of the port (no training, a few seconds):

```bash
UQ_EVIDENCE_DIR=<folder with the original notebooks> uv run --group reproduce pytest -m repro tests/test_repro_port.py
```

## What is where

| File | Ports | Job |
|---|---|---|
| `freeze_evidence.py` | — | Step 1: hash the originals, extract their saved outputs, write stripped copies (REPRO-5) |
| `EVIDENCE.md`, `evidence_external.csv`, `provenance/` | — | The evidence record and the notebooks' saved outputs |
| `thesis_data.py` | cells 2–7 | The sine benchmark as published; the corrected test noise for rung 4 (DATA-3) |
| `thesis_models.py` | the model cells | The five architectures, unchanged (ADR-0002) |
| `thesis_train.py` | the training cells | The five training loops, quirks included (see `DEVIATIONS.md`) |
| `thesis_predict.py` | `plot_with_confidence_interval`, first half | The predictive samples each notebook drew (1, 50, 5, 500, 50) |
| `sigma.py` | `plot_with_confidence_interval`, the σ and band lines | The published σ formulas, verbatim, and the corrected one (`uqcalibrate.total_std`); the bands; the count |
| `run_all.py` | the last cell of each notebook | Three test sets × 10 seeded trainings per model; every trained model scored at each rung |
| `compare.py` | — | `output/comparison.md`: Table 32 three ways, the DONN ladder, the REPRO-2b check |
| `plot_bands.py` | `plot_with_confidence_interval`, the drawing | Band plots from the saved samples |
| `published_values.csv` | — | The published numbers, transcribed from the PDF with their table (REPRO-5d) |
| `DEVIATIONS.md` | — | Every way the port differs from the notebooks, with reasons (REPRO-4) |

## The changes, line by line

The notebooks compute σ and the band in `plot_with_confidence_interval`. These are the lines the
erratum corrects; nothing else in the computation changes.

**Deep operator network** (`Refactor_donn.ipynb`, cell 9; ERRATA.md E-1):

```python
# published
stds = torch.stack(mus).std(axis=0).detach().numpy()**(1/2) + \
            torch.stack(vars).mean(axis=0).detach().numpy()**(1/2)
# corrected: variances added, one square root (MATH-1)
stds = uqcalibrate.total_std(torch.stack(mus).squeeze(-1).numpy(), torch.stack(vars).squeeze(-1).numpy())
```

**Deep ensemble** (`Refactor_denn.ipynb`, cell 10; E-2): the noise variances are collected and never
used, and the extra square root is there too.

```python
# published
stds = torch.stack(mus).std(axis=0).detach().numpy()**(1/2)
# corrected
stds = uqcalibrate.total_std(torch.stack(mus).squeeze(-1).numpy(), torch.stack(vars).squeeze(-1).numpy())
```

**Simple network** (`Refactor_snn.ipynb`, cell 9): `sigma = var.detach().numpy()**(1/2)` is already
the law of total variance for a single network (no disagreement term); `total_std` returns the same
value. Nothing changes.

**Bayesian network and MC dropout** (`Refactor_bnn.ipynb` cell 11, `Refactor_mcdnn.ipynb` cell 10):
`stds = preds.std(axis=0)`. These models predict no noise term, so their σ is the spread of their
samples only; `total_std` with a zero noise term gives the same spread (divided by S instead of
S − 1). They are reported as epistemic-only and not ranked against the other three (MODEL-3,
ADR-0002).

**The band, every notebook** (E-4):

```python
# published
lower_bound = mu - 2 * sigma
upper_bound = mu + 2 * sigma
# corrected (MATH-2): z = inverse-normal(0.975) = 1.959964
lower_bound = mu - 1.959964 * sigma
upper_bound = mu + 1.959964 * sigma
```

**The test noise, DONN rung 4 only** (`Refactor_donn.ipynb`, cells 3–4; E-3, DATA-3): the published
test set is `sample_dataset(-10, 10, 200)`, whose noise law `|10 − |x|| / 16` is larger than the
training law `|7 − |x|| / 16` at every shared x and is drawn from the same `random_state=0`. The
corrected test set keeps the grid and draws its noise from the training law with its own seed.

## What the output contains

| File | Contents |
|---|---|
| `output/runs.csv` | one row per model × test set × run × rung: coverage, mean band width, mean σ, NLL, MSE, and the notebook's own loss metrics |
| `output/summary.csv` | mean and SD over the 10 runs, the published value and SD beside, the REPRO-2b check |
| `output/comparison.md` | the tables quoted in `ERRATA.md` |
| `output/samples/*.npz` | the predictive samples every number was scored from |
| `output/figures/*.png` | band plots |
| `output/environment.json` | versions, seeds, source hashes |
