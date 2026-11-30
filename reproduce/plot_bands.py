"""Band plots from the saved predictive samples: the published band next to the corrected band.

    python -m reproduce.plot_bands [--results reproduce/output] [--run 0]

For each model, the full test set of one run: the test points, the predicted mean, the published
band (the notebook's sigma, ±2σ) and the corrected band (uqcalibrate.total_std, ±1.96σ). The DONN
gets a second figure, one panel per rung of the ladder. Figures go to <results>/figures/.
Nothing is computed here that is not already in output/samples; the plots only draw it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from reproduce import sigma as sg  # noqa: E402
from reproduce import thesis_data as data  # noqa: E402

INK, BLUE, ORANGE, MUTED, PAPER = "#14213D", "#2A5BD7", "#C2410C", "#5B6578", "#FFFFFF"
MODEL_NAMES = {
    "snn": "Simple NN",
    "donn": "Deep operator NN",
    "denn": "Deep ensemble",
    "bnn": "Bayesian NN (epistemic only)",
    "mcdo": "MC dropout (epistemic only)",
}


def load(results: Path, model: str, test_set: str, run: int):
    z = np.load(results / "samples" / f"{model}_{test_set}_run{run}.npz")
    noise = z["noise_vars"] if z["noise_vars"].size else None
    return z["means"], noise


def draw_band(ax, x, mu, sigma, zval, color, label):
    order = np.argsort(x)
    ax.fill_between(
        x[order],
        (mu - zval * sigma)[order],
        (mu + zval * sigma)[order],
        color=color,
        alpha=0.18,
        lw=0,
        label=label,
    )
    ax.plot(x[order], (mu - zval * sigma)[order], color=color, lw=1.2)
    ax.plot(x[order], (mu + zval * sigma)[order], color=color, lw=1.2)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.axvline(data.START, color=MUTED, lw=0.8, ls="--")
    ax.axvline(data.END, color=MUTED, lw=0.8, ls="--")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("x", color=MUTED)
    ax.set_ylim(-2.2, 2.2)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=Path("reproduce/output"))
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    figs = args.results / "figures"
    figs.mkdir(exist_ok=True)
    test = data.published_test_sets()["full"]
    x, y = test.x, test.y

    # one figure, five panels: published band vs corrected band for each model
    models = [
        m
        for m in MODEL_NAMES
        if (args.results / "samples" / f"{m}_full_run{args.run}.npz").exists()
    ]
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.2 * len(models), 3.8), facecolor=PAPER, squeeze=False
    )
    for ax, model in zip(axes[0], models, strict=True):
        means, noise = load(args.results, model, "full", args.run)
        mu = sg.predicted_mean(means)
        s_pub, s_fix = (
            sg.published_sigma(model, means, noise),
            sg.corrected_sigma(model, means, noise),
        )
        ax.scatter(x, y, s=8, color=MUTED, alpha=0.6, lw=0, label="test points")
        ax.plot(np.sort(x), mu[np.argsort(x)], color=INK, lw=1.4, label="predicted mean")
        draw_band(
            ax,
            x,
            mu,
            s_pub,
            sg.Z_PUBLISHED,
            ORANGE,
            f"published band (±2σ): "
            f"{sg.coverage_percent(y, mu, s_pub, sg.Z_PUBLISHED):.1f}% inside",
        )
        draw_band(
            ax,
            x,
            mu,
            s_fix,
            sg.Z_CORRECT,
            BLUE,
            f"corrected band (±1.96σ): "
            f"{sg.coverage_percent(y, mu, s_fix, sg.Z_CORRECT):.1f}% inside",
        )
        style(ax, MODEL_NAMES[model])
        ax.legend(fontsize=7, loc="lower left", frameon=False)
    fig.suptitle(
        f"Full test set, run {args.run}: the notebook's band and the corrected band "
        "on the same trained model",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(figs / f"bands_all_models_run{args.run}.png", dpi=150)

    # the DONN ladder, one panel per rung
    if "donn" in models:
        means, noise = load(args.results, "donn", "full", args.run)
        mu = sg.predicted_mean(means)
        rungs = [
            (
                "1 published formulas",
                sg.published_sigma("donn", means, noise),
                sg.Z_PUBLISHED,
                x,
                y,
                mu,
            ),
            (
                "2 + law of total variance",
                sg.corrected_sigma("donn", means, noise),
                sg.Z_PUBLISHED,
                x,
                y,
                mu,
            ),
            ("3 + band = 1.96σ", sg.corrected_sigma("donn", means, noise), sg.Z_CORRECT, x, y, mu),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), facecolor=PAPER)
        for ax, (label, sigma, zval, xx, yy, mm) in zip(axes, rungs, strict=True):
            ax.scatter(xx, yy, s=8, color=MUTED, alpha=0.6, lw=0)
            ax.plot(np.sort(xx), mm[np.argsort(xx)], color=INK, lw=1.4)
            draw_band(
                ax,
                xx,
                mm,
                sigma,
                zval,
                BLUE if "law" in label or "1.96" in label else ORANGE,
                f"{sg.coverage_percent(yy, mm, sigma, zval):.1f}% inside",
            )
            style(ax, f"Rung {label}")
            ax.legend(fontsize=8, loc="lower left", frameon=False)
        fig.suptitle(
            f"DONN, full test set, run {args.run}: the correction ladder on one trained model "
            "(rung 4 changes the test data, see the table)",
            x=0.01,
            ha="left",
            fontsize=12,
            color=INK,
        )
        fig.tight_layout()
        fig.savefig(figs / f"donn_ladder_run{args.run}.png", dpi=150)
    print(f"figures written to {figs}")


if __name__ == "__main__":
    main()
