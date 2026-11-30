"""Checks of the erratum's port of the thesis notebooks (MISSION REPRO-3, REPRO-4, REPRO-5).

None of these trains a model, so they run in seconds. They need PyTorch (the `reproduce`
dependency group); without it the whole module is skipped, which keeps the package's own test run
free of PyTorch (API-5). Run them with:

    uv run --group reproduce pytest -m repro tests/test_repro_port.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nbformat = pytest.importorskip("nbformat")

from reproduce import sigma as sg  # noqa: E402
from reproduce import thesis_data as data  # noqa: E402
from reproduce import thesis_models as models  # noqa: E402

import uqcalibrate as uqc  # noqa: E402

pytestmark = pytest.mark.repro
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("Refactor_snn", "Refactor_donn", "Refactor_denn", "Refactor_bnn", "Refactor_mcdnn")


@pytest.mark.rule("REPRO-4")
def test_data_generator_is_the_notebooks_cell_3():
    """300 training points on an even grid over [-7, 7]; the noise law and the seed as published."""
    x, y = data.sample_dataset(data.START, data.END, data.N_TRAIN)
    assert x.shape == y.shape == (300,)
    assert x[0] == -7
    assert x[-1] == 7
    x2, y2 = data.sample_dataset(data.START, data.END, data.N_TRAIN)
    assert np.array_equal(y, y2), "random_state=0 makes the draw repeatable"
    # noise sd |7 - |x|| / 16 is zero at the ends, so y equals sin(x/2) exactly there (E-3's law)
    assert y[0] == pytest.approx(np.sin(-7 / 2))
    assert y[-1] == pytest.approx(np.sin(7 / 2))
    assert data.training_noise_sd(np.array([0.0, 7.0, 10.0])) == pytest.approx(
        [7 / 16, 0.0, 3 / 16]
    )


@pytest.mark.rule("REPRO-4")
def test_test_set_splits_are_140_and_60():
    """Cells 4-6: 200 points on [-10, 10]; 140 within the training range, 60 outside."""
    sets = data.published_test_sets()
    assert len(sets["full"].x) == 200
    assert len(sets["in_range"].x) == 140
    assert len(sets["out_of_range"].x) == 60
    assert np.all(np.abs(sets["in_range"].x) <= 7)
    assert np.all(np.abs(sets["out_of_range"].x) > 7)
    # E-3: the published test noise at x = 0 is 10/16, larger than the training noise 7/16
    x = sets["full"].x
    published_sd = np.abs((10 + 10) / 2 - np.abs(x)) / 16
    assert published_sd[np.argmin(np.abs(x))] == pytest.approx(10 / 16, abs=0.01)


@pytest.mark.rule("DATA-3")
def test_corrected_test_set_uses_the_training_law_and_its_own_stream():
    """Rung 4 (P-05): same grid, noise sd |7 - |x|| / 16, a draw that is not the training stream."""
    xc, yc = data.corrected_test_dataset(seed=1)
    xp, yp = data.sample_dataset(-10, 10, 200)
    assert np.array_equal(xc, xp), "the grid is unchanged"
    assert not np.array_equal(yc, yp), "the noise draw is a different stream"
    assert np.array_equal(yc, data.corrected_test_dataset(seed=1)[1]), "and it is seeded"
    assert yc[np.argmin(np.abs(xc - 7))] == pytest.approx(np.sin(3.5), abs=0.02), (
        "noise vanishes at |x| = 7"
    )


@pytest.mark.rule("REPRO-4")
def test_published_sigma_is_the_notebook_line():
    """published_sigma('donn') is `std(mus)**(1/2) + mean(vars)**(1/2)` in torch, as cell 9 did."""
    g = torch.Generator().manual_seed(0)
    mus = torch.randn(50, 7, generator=g)
    vars_ = torch.rand(50, 7, generator=g) + 0.1
    notebook = torch.stack(list(mus)).std(axis=0).numpy() ** (1 / 2) + torch.stack(
        list(vars_)
    ).mean(axis=0).numpy() ** (1 / 2)
    port = sg.published_sigma(
        "donn", mus.numpy().astype(np.float64), vars_.numpy().astype(np.float64)
    )
    assert np.allclose(port, notebook, rtol=1e-5)
    denn = sg.published_sigma("denn", mus.numpy(), vars_.numpy())
    assert np.allclose(denn, torch.stack(list(mus)).std(axis=0).numpy() ** (1 / 2), rtol=1e-5)
    assert np.allclose(
        sg.published_sigma("bnn", mus.numpy(), None),
        mus.std(axis=0, unbiased=True).numpy(),
        rtol=1e-5,
    )
    assert np.allclose(
        sg.published_sigma("snn", mus[:1].numpy(), vars_[:1].numpy()),
        np.sqrt(vars_[0].numpy()),
        rtol=1e-6,
    )


@pytest.mark.rule("MATH-1")
def test_corrected_sigma_is_total_std_the_three_four_five_case():
    """Two passes at -3 and +3 reporting noise variance 16: correct sigma 5; published line 6.06."""
    means, noise = np.array([[-3.0], [3.0]]), np.array([[16.0], [16.0]])
    assert sg.corrected_sigma("donn", means, noise) == pytest.approx([5.0])
    assert sg.corrected_sigma("donn", means, noise) == pytest.approx(uqc.total_std(means, noise))
    assert sg.published_sigma("donn", means, noise) == pytest.approx(
        [np.sqrt(np.sqrt(18)) + 4], abs=1e-9
    )  # 6.0598
    # epistemic-only models: total_std with zero noise is the population spread of the samples
    assert sg.corrected_sigma("mcdo", means, None) == pytest.approx([3.0])


@pytest.mark.rule("MATH-2")
def test_bands_and_counting_match_uqcalibrate():
    """z = 2 as published, z = 1.959964 corrected; the inclusive count equals uqc.coverage."""
    assert sg.Z_PUBLISHED == 2.0
    assert sg.Z_CORRECT == pytest.approx(1.959964, abs=1e-6)
    rng = np.random.default_rng(3)
    mu, sigma = rng.normal(size=300), rng.uniform(0.2, 1.0, size=300)
    y = mu + sigma * rng.standard_normal(300)
    assert sg.coverage_percent(y, mu, sigma, sg.Z_CORRECT) == pytest.approx(
        100 * uqc.coverage(y, mu, sigma, 0.95)
    )
    assert (
        sg.coverage_percent(np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([0.5, 0.5]), 2.0)
        == 100.0
    ), "boundary counts as inside"


@pytest.mark.rule("REPRO-4")
def test_parameter_counts_match_table_31():
    """Table 31's counts for the four single networks; E-8: the ensemble is five members, 19,510."""
    assert models.parameter_count(models.SimpleNet()) == 3902
    assert models.parameter_count(models.DeepONet()) == 3922
    assert models.parameter_count(models.MCDO()) == 3966
    assert models.parameter_count(models.make_deep_ensemble()) == 5 * 3902 == 19510
    pytest.importorskip("blitz")
    assert models.parameter_count(models.make_bayesian_network()) == 3832


@pytest.mark.rule("REPRO-5")
def test_stripped_copies_hold_the_originals_code_and_no_outputs():
    """REPRO-5b: the copies hold no outputs and, given the originals, the same code cells."""
    originals = (
        Path(os.environ.get("UQ_EVIDENCE_DIR", "")) if os.environ.get("UQ_EVIDENCE_DIR") else None
    )
    for name in NOTEBOOKS:
        copy = nbformat.read(ROOT / "legacy" / "notebooks" / f"{name}.ipynb", as_version=4)
        assert all(
            not c.get("outputs") and c.get("execution_count") is None
            for c in copy.cells
            if c.cell_type == "code"
        )
        if originals and (originals / f"{name}.ipynb").exists():
            original = nbformat.read(originals / f"{name}.ipynb", as_version=4)
            assert [c.source for c in copy.cells] == [c.source for c in original.cells], name
    if originals is None:
        pytest.skip(
            "set UQ_EVIDENCE_DIR to the folder with the original notebooks to compare code cells"
        )


@pytest.mark.rule("REPRO-5")
def test_evidence_and_provenance_records_exist():
    """REPRO-5a and 5c: EVIDENCE.md names every evidence file; one provenance file per notebook."""
    evidence = (ROOT / "reproduce" / "EVIDENCE.md").read_text(encoding="utf-8")
    for name in NOTEBOOKS:
        assert f"{name}.ipynb" in evidence
        outputs = json.loads(
            (ROOT / "reproduce" / "provenance" / f"{name}.json").read_text(encoding="utf-8")
        )
        assert outputs
        assert {"cell", "code_cell", "output_type"} <= set(outputs[0])
    assert "UQ_DNN_Thesis.pdf" in evidence
    ishigami_rows = [
        line for line in evidence.splitlines() if line.startswith("| Ishigami_thesis_files/")
    ]
    assert len(ishigami_rows) == 12, "the 12 Ishigami notebook files, hashed where they live"


@pytest.mark.rule("REPRO-5")
def test_published_values_carry_table_32():
    """REPRO-5d: the golden values are transcribed from the PDF with their table."""
    import csv

    with (ROOT / "reproduce" / "published_values.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] == "coverage_95"]
    assert len(rows) == 15
    assert all("Table" in r["source"] for r in rows)
    full = {r["model"]: float(r["mean"]) for r in rows if r["test_set"] == "full"}
    assert full == {"snn": 63.45, "donn": 89.05, "bnn": 13.3, "mcdo": 52.15, "denn": 59.7}
