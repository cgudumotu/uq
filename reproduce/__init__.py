"""The erratum's reproduction: the thesis notebooks ported cell by cell, run with fixed seeds.

Nothing here is imported by the installable package (MISSION API-5). The published computation is
kept exactly as the notebooks wrote it, next to the corrected computation, so a reader can see what
each change does (ERRATA.md, correction ladder).

Modules
-------
freeze_evidence   step 1: hash the originals, extract their saved outputs, write stripped copies
thesis_data       the sine benchmark as cells 2-7 built it; the corrected test noise (P-05)
thesis_models     the five architectures, unchanged (ADR-0002)
thesis_train      the five training loops as the notebooks ran them
thesis_predict    one function per model that returns predictive samples (means, noise variances)
sigma             the published sigma formulas, verbatim, and the corrected one
                  (uqcalibrate.total_std)
run_all           the one command: python -m reproduce.run_all
check_independent recomputes ERRATA.md's numbers from the saved samples with separate code
"""
