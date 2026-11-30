"""The one command: re-run the thesis's sine benchmark with fixed seeds, published and corrected.

    python -m reproduce.run_all                       # all five models, 10 runs per test set
    python -m reproduce.run_all --models donn --runs 2  # a quick look

What it does, model by model, exactly as the notebooks' last cell did (Refactor_donn cell 12):
for each of the three test sets (full, in range, out of range) train 10 fresh models, so the
three columns of Table 32 come from three independent sets of 10 trainings. Every run gets its
own seed (`--seed-base` + 10 * test-set index + run), so the whole thing replays.

For every trained model the SAME predictive samples are then scored several ways, so each step of
the correction ladder changes exactly one thing (ERRATA.md E-1, correction ladder):

    rung 1   published  : the notebook's sigma formula, band = mean +/- 2 sigma
    rung 2   sigma_fix  : sigma = uqcalibrate.total_std,   band = mean +/- 2 sigma      (MATH-1)
    rung 3   band_fix   : sigma = total_std,               band = mean +/- 1.96 sigma   (MATH-2)
    rung 4   noise_fix  : as rung 3, scored on a test set whose noise follows the training law
                          and its own random stream (E-3, P-05)             [DONN only]

Carol's decision of 2026-11-02: the full ladder for the DONN; rungs 1 and 2 (sigma only) for the
other four models, so the corrected Table 32 compares like with like.

Outputs (default folder reproduce/output/, MISSION REPRO-1):
    runs.csv          one row per model x test set x run x rung
    summary.csv       mean and standard deviation over the 10 runs, next to the published values
    environment.json  versions, seeds, hashes of the reproduce/ sources
    samples/<model>_<set>_run<k>.npz   the predictive samples each row was scored from
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import uqcalibrate as uqc
from reproduce import sigma as sg
from reproduce import thesis_data as data
from reproduce import thesis_models as models
from reproduce import thesis_predict as predict
from reproduce import thesis_train as train

MODELS = ("snn", "donn", "denn", "bnn", "mcdo")
TEST_SETS = ("full", "in_range", "out_of_range")
CORRECTED_TEST_SEED = (
    1  # rung 4: one corrected test set, drawn once, stream != the training set's 0
)


def train_one(model: str, seed: int, train_set: data.TestSet, test_set: data.TestSet):
    """Seed, build, train: returns (trained model or members, TrainingRecord)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_loader, test_loader = train_set.loader(gen), test_set.loader(gen)
    if model == "snn":
        net = models.SimpleNet()
        return net, train.train_gaussian_net(net, train_loader, test_loader)
    if model == "donn":
        net = models.DeepONet()
        return net, train.train_gaussian_net(net, train_loader, test_loader)
    if model == "denn":
        members = models.make_deep_ensemble()
        return members, train.train_deep_ensemble(members, train_loader, test_loader)
    if model == "bnn":
        net = models.make_bayesian_network()
        return net, train.train_bayesian_net(
            net, train_loader, test_loader, len(train_set.x), len(test_set.x)
        )
    if model == "mcdo":
        net = models.MCDO()
        return net, train.train_mc_dropout(net, train_loader, test_loader)
    raise ValueError(model)


def predict_samples(model: str, net, x: torch.Tensor):
    if model == "snn":
        return predict.simple_net(net, x)
    if model == "donn":
        return predict.deep_operator_net(net, x)
    if model == "denn":
        return predict.deep_ensemble(net, x)
    if model == "bnn":
        return predict.bayesian_net(net, x)
    if model == "mcdo":
        return predict.mc_dropout(net, x)
    raise ValueError(model)


def score(y: np.ndarray, means: np.ndarray, noise_vars, model: str, rung: str) -> dict:
    """One rung's numbers from one set of predictive samples."""
    mu = sg.predicted_mean(means)
    if rung == "published":
        sigma, z = sg.published_sigma(model, means, noise_vars), sg.Z_PUBLISHED
    elif rung == "sigma_fix":
        sigma, z = sg.corrected_sigma(model, means, noise_vars), sg.Z_PUBLISHED
    else:  # band_fix, noise_fix
        sigma, z = sg.corrected_sigma(model, means, noise_vars), sg.Z_CORRECT
    sigma = np.maximum(
        sigma, 1e-12
    )  # a zero sigma (epistemic-only model, identical samples) would break the NLL
    return {
        "rung": rung,
        "coverage_pct": sg.coverage_percent(y, mu, sigma, z),
        "mean_band_width": sg.band_width(sigma, z),
        "mean_sigma": float(np.mean(sigma)),
        "nll": uqc.gaussian_nll(y, mu, sigma),
        "mse": float(np.mean((y - mu) ** 2)),
    }


def run(models_to_run: tuple[str, ...], runs: int, seed_base: int, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    train_set = data.training_set()
    published = data.published_test_sets()
    corrected = data.corrected_test_sets(CORRECTED_TEST_SEED)
    rows = []
    for model in models_to_run:
        for set_index, set_name in enumerate(TEST_SETS):
            test_set = published[set_name]
            x_test, y_test = test_set.tensors[0], test_set.y
            for k in range(runs):
                seed = seed_base + 10 * set_index + k
                t0 = time.time()
                net, record = train_one(model, seed, train_set, test_set)
                means, noise_vars = predict_samples(model, net, x_test)
                np.savez_compressed(
                    out / "samples" / f"{model}_{set_name}_run{k}.npz",
                    means=means,
                    noise_vars=noise_vars if noise_vars is not None else np.array([]),
                )
                rungs = ["published", "sigma_fix"] + (
                    ["band_fix", "noise_fix"] if model == "donn" else []
                )
                for rung in rungs:
                    if rung == "noise_fix":
                        x_c, y_c = corrected[set_name].tensors[0], corrected[set_name].y
                        means_c, noise_c = predict_samples(model, net, x_c)
                        scored = score(y_c, means_c, noise_c, model, rung)
                    else:
                        scored = score(y_test, means, noise_vars, model, rung)
                    rows.append(
                        {
                            "model": model,
                            "test_set": set_name,
                            "n_points": len(y_test),
                            "run": k,
                            "seed": seed,
                            **scored,
                            "train_loss_notebook": record.train_loss,
                            "test_loss_notebook": record.test_loss,
                            "mse_train_notebook": record.mse_train,
                            "mse_test_notebook": record.mse_test,
                            "seconds": round(time.time() - t0, 1),
                        }
                    )
                print(
                    f"{model:4s} {set_name:12s} run {k} seed {seed}: "
                    + "  ".join(
                        f"{r['rung']} {r['coverage_pct']:.2f}%"
                        for r in rows
                        if r["model"] == model and r["test_set"] == set_name and r["run"] == k
                    ),
                    f" ({rows[-1]['seconds']}s)",
                    flush=True,
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    summarize(df, out)
    write_environment(out, models_to_run, runs, seed_base)
    return df


def summarize(df: pd.DataFrame, out: Path) -> None:
    """Mean and SD over runs for every model x test set x rung, with the published values beside."""
    pub = pd.read_csv(Path(__file__).with_name("published_values.csv"))
    pub_cov = pub[pub.metric == "coverage_95"].set_index(["model", "test_set"])
    g = df.groupby(["model", "test_set", "rung"], sort=False)
    summary = g.agg(
        runs=("run", "count"),
        coverage_mean=("coverage_pct", "mean"),
        coverage_sd=("coverage_pct", "std"),
        band_width_mean=("mean_band_width", "mean"),
        nll_mean=("nll", "mean"),
        nll_sd=("nll", "std"),
        mse_mean=("mse", "mean"),
        mse_sd=("mse", "std"),
    ).reset_index()
    summary["published_coverage"] = [
        pub_cov.loc[(m, s), "mean"] for m, s in zip(summary.model, summary.test_set, strict=True)
    ]
    summary["published_sd"] = [
        pub_cov.loc[(m, s), "sd"] for m, s in zip(summary.model, summary.test_set, strict=True)
    ]
    # REPRO-2b (P-07, decided 2026-11-02): the published mean counts as reproduced when it lies
    # within 3 standard errors of the difference of two 10-run means,
    # 3 * sqrt(SD_pub^2/10 + SD_rerun^2/10).
    se_diff = np.sqrt(summary.published_sd**2 / 10 + summary.coverage_sd**2 / summary.runs)
    summary["published_minus_rerun"] = summary.published_coverage - summary.coverage_mean
    summary["se_of_difference"] = se_diff
    summary["within_3_se"] = np.where(
        summary.rung == "published", (summary.published_minus_rerun.abs() <= 3 * se_diff), np.nan
    )
    summary.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + summary.round(3).to_string(index=False))


def write_environment(out: Path, models_to_run, runs, seed_base) -> None:
    src = Path(__file__).parent
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.glob("*.py"))}
    env = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "uqcalibrate": uqc.__version__,
        "models": list(models_to_run),
        "runs_per_test_set": runs,
        "seed_base": seed_base,
        "corrected_test_seed": CORRECTED_TEST_SEED,
        "reproduce_sources_sha256": hashes,
    }
    try:
        import blitz  # noqa: F401

        env["blitz-bayesian-pytorch"] = __import__("importlib.metadata").metadata.version(
            "blitz-bayesian-pytorch"
        )
    except Exception:  # noqa: BLE001
        env["blitz-bayesian-pytorch"] = "not installed"
    (out / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--models", default=",".join(MODELS), help="comma-separated subset of " + ",".join(MODELS)
    )
    ap.add_argument("--runs", type=int, default=10, help="trainings per test set (thesis: 10)")
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("reproduce/output"))
    args = ap.parse_args()
    chosen = tuple(m.strip() for m in args.models.split(","))
    unknown = set(chosen) - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown model(s): {sorted(unknown)}; choose from {MODELS}")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    run(chosen, args.runs, args.seed_base, args.out)


if __name__ == "__main__":
    main()
