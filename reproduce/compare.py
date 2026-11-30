"""Turn output/summary.csv into the tables the erratum quotes: published vs re-run vs corrected.

    python -m reproduce.compare [--results reproduce/output]

Writes <results>/comparison.md with three tables:

1. Table 32 as published, re-run (rung 1, published formulas with seeds) and corrected
   (sigma by the law of total variance, MATH-1), for the five models and three test sets.
2. The DONN correction ladder (ERRATA.md E-1): one row per rung, the three coverages, the mean
   band width and the NLL.
3. The REPRO-2b check: is each published mean within 3 standard errors of the seeded re-run?

Every number is read from summary.csv; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAMES = {
    "snn": "Simple NN",
    "donn": "Deep operator NN",
    "bnn": "Bayesian NN",
    "mcdo": "MC dropout",
    "denn": "Deep ensemble",
}
SET_NAMES = {
    "full": "full test set",
    "in_range": "within training range",
    "out_of_range": "outside training range",
}
SET_SIZES = {"full": 200, "in_range": 140, "out_of_range": 60}
RUNG_NAMES = {
    "published": ("1", "published formulas, seeded"),
    "sigma_fix": ("2", "+ sigma by the law of total variance"),
    "band_fix": ("3", "+ band = 1.96 sigma"),
    "noise_fix": ("4", "+ test noise from the training law"),
}


def fmt(mean: float, sd: float) -> str:
    return f"{mean:.2f} ± {sd:.2f}"


def row(*cells: object) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def header(*cells: str) -> list[str]:
    return [row(*cells), "|" + "---|" * len(cells)]


def pick(summary: pd.DataFrame, model: str, test_set: str, rung: str) -> pd.Series | None:
    r = summary[(summary.model == model) & (summary.test_set == test_set) & (summary.rung == rung)]
    return None if r.empty else r.iloc[0]


def table_32(summary: pd.DataFrame) -> str:
    lines = header(
        "Model",
        "Test set",
        "n",
        "Published (Table 32)",
        "Re-run, published formulas",
        "Corrected sigma (rung 2)",
    )
    for model in MODEL_NAMES:
        for s in SET_NAMES:
            p, f = pick(summary, model, s, "published"), pick(summary, model, s, "sigma_fix")
            if p is None or f is None:
                continue
            lines.append(
                row(
                    MODEL_NAMES[model],
                    SET_NAMES[s],
                    SET_SIZES[s],
                    fmt(p.published_coverage, p.published_sd),
                    fmt(p.coverage_mean, p.coverage_sd),
                    fmt(f.coverage_mean, f.coverage_sd),
                )
            )
    return "\n".join(lines)


def ladder(summary: pd.DataFrame) -> str:
    lines = header(
        "Rung",
        "Change",
        "Coverage, full test",
        "Within range",
        "Outside range",
        "Mean 95% band width (full)",
        "NLL (full)",
    )
    pub = {s: pick(summary, "donn", s, "published") for s in SET_NAMES}
    lines.append(
        row(
            "0",
            "Published (Table 32)",
            *(fmt(pub[s].published_coverage, pub[s].published_sd) for s in SET_NAMES),
            "not reported",
            "not reported",
        )
    )
    for rung, (number, label) in RUNG_NAMES.items():
        rows = {s: pick(summary, "donn", s, rung) for s in SET_NAMES}
        full = rows["full"]
        lines.append(
            row(
                number,
                label,
                *(fmt(rows[s].coverage_mean, rows[s].coverage_sd) for s in SET_NAMES),
                f"{full.band_width_mean:.3f}",
                f"{full.nll_mean:.3f} ± {full.nll_sd:.3f}",
            )
        )
    return "\n".join(lines)


def repro_2b_check(summary: pd.DataFrame) -> str:
    lines = header(
        "Model",
        "Test set",
        "Published mean ± SD",
        "Re-run mean ± SD",
        "SE of the difference",
        "Published − re-run",
        "Within 3 SE (REPRO-2b)",
    )
    for model in MODEL_NAMES:
        for s in SET_NAMES:
            r = pick(summary, model, s, "published")
            if r is None:
                continue
            se = np.sqrt(r.published_sd**2 / 10 + r.coverage_sd**2 / r.runs)
            ok = abs(r.published_minus_rerun) <= 3 * se
            lines.append(
                row(
                    MODEL_NAMES[model],
                    SET_NAMES[s],
                    fmt(r.published_coverage, r.published_sd),
                    fmt(r.coverage_mean, r.coverage_sd),
                    f"{se:.2f}",
                    f"{r.published_minus_rerun:+.2f}",
                    "yes" if ok else "NO",
                )
            )
    return "\n".join(lines)


INTRO = (
    'Coverage of the "95%" band in percent, mean ± standard deviation over the seeded runs. '
    "Re-run = the notebooks' own formulas with fixed seeds. Corrected = sigma by the law of "
    "total variance (uqcalibrate.total_std), everything else as published (band still ± 2 "
    "sigma), so the comparison is like for like."
)
CHECK_INTRO = (
    "The published numbers were produced without seeds, so agreement is statistical (MISSION "
    "REPRO-2b, P-07): the published 10-run mean should lie within 3 standard errors of the "
    "difference of two 10-run means, 3 · sqrt(SD_published² / 10 + SD_rerun² / 10), of the "
    "re-run mean. REPRO-2b binds the DONN only; the other rows are shown as a check of the port."
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=Path("reproduce/output"))
    args = ap.parse_args()
    summary = pd.read_csv(args.results / "summary.csv")
    env_path = args.results / "environment.json"
    env = env_path.read_text(encoding="utf-8") if env_path.exists() else "{}"
    text = "\n\n".join(
        [
            "# Published vs re-run vs corrected",
            "Generated by `reproduce/compare.py` from `summary.csv`; do not edit by hand.",
            INTRO,
            "## Table 32, three ways",
            table_32(summary),
            "## The DONN correction ladder (ERRATA.md E-1)",
            ladder(summary),
            "## REPRO-2b: does the seeded re-run of the published computation land where the "
            "thesis did?",
            CHECK_INTRO,
            repro_2b_check(summary),
            "## Environment",
            "```json\n" + env + "\n```",
        ]
    )
    (args.results / "comparison.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
