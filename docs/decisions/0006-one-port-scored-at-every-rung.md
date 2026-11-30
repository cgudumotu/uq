# ADR-0006: One port of each notebook, scored at every rung of the correction ladder

- **Status:** Proposed (drafted 2026-11-07 from Carol's decisions of 2026-11-02; awaiting her acceptance). Supersedes part of ADR-0001.
- **Date:** 2026-11-07
- **Decided by:** Carol (the run matrix and the location, 2026-11-02); the layout by Claude, for her review
- **Rules affected:** MISSION REPRO-1, REPRO-3, REPRO-4; TECH-STACK §4 (the `reproduce` dependency group)

## Context

On 2026-11-02 Carol decided that the erratum re-runs all five architectures with the corrected σ
(the full correction ladder for the DONN, the σ fix alone for the other four), inside `uq/`, in
the cloud. ADR-0001 had planned a faithful port of `Refactor_donn.ipynb` only, under
`reproduce/published/`, and no port of the other four notebooks.

Two facts shape the layout:

1. The five notebooks share their data generator, loaders and training skeleton cell for cell;
   only the model class, the loss and the σ line differ. Re-running the four other models with a
   corrected σ requires porting their model and training cells anyway, and the Bayesian network
   cannot run without `blitz-bayesian-pytorch` (ADR-0002 keeps the thesis architectures).
2. Every rung of the ladder except the last changes how predictions are *scored*, not how models
   are *trained*. Scoring the same trained models and the same predictive samples at each rung
   isolates each change exactly; retraining per rung would mix the change with run-to-run noise
   (SD 1.2 to 5 points on these tables).

## Decision

- `reproduce/` holds one port of each notebook, split by job: `thesis_data`, `thesis_models`,
  `thesis_train`, `thesis_predict`. The published σ formulas (verbatim) and the corrected one
  (`uqcalibrate.total_std`) sit side by side in `reproduce/sigma.py`; `run_all.py` trains each
  model once per seed and scores the same predictive samples at every rung.
- REPRO-3's quarantine is kept in substance: no published formula exists under `src/`, and the
  package offers only the corrected computation. Its letter changes from "`reproduce/published/`"
  to "`reproduce/`, never `src/`".
- The published σ formulas of the simple net, deep ensemble, Bayesian net and MC dropout are kept
  in `sigma.py` and scored as rung 1 **only as a check that the port is faithful** (each lands
  within 3 standard errors of Table 32). They are never used for a corrected number, and REPRO-2b
  still binds the DONN only. *Carol decides whether this check stays or is dropped.*
- The `reproduce` dependency group is restored with `blitz-bayesian-pytorch` (the thesis BNN),
  PyTorch (CPU build), SciPy, pandas, matplotlib and nbformat.

## Consequences

- Each rung of the DONN ladder differs from the previous one in exactly one thing, on the same 30
  trained models (ERRATA.md E-1). Rung 4 changes only the test set.
- The corrected Table 32 is like for like: every model's σ goes through `total_std`, every band
  is ±2σ as published, every test set is the published one.
- The run takes about 25 minutes on a laptop CPU and replays bit for bit on the same software
  versions (checked 2026-11-07: two seeds of the DONN and MC dropout re-run identical).
- ADR-0001's "no port of the other four notebooks" and "drop blitz" are superseded; its scope for
  REPRO-2b (DONN only) stands.
