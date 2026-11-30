"""Predictive samples from each trained model, as `plot_with_confidence_interval` drew them.

Every function returns `(means, noise_vars)`:

* `means`      shape (S, n): one predicted mean per sample s and test point i;
* `noise_vars` shape (S, n): the noise variance each sample reports, or None for the two models
                             that have no noise output (BNN, MC dropout: epistemic only, ADR-0002).

S is what each notebook used: 1 pass for the simple net, 50 passes for the DONN (`modelSamples`),
the 5 members for the ensemble, 500 posterior samples for the Bayesian net, 50 dropout samples for
MC dropout. The models stay in training mode, as in the notebooks (none of them calls `.eval()`),
which is what keeps dropout and the DONN's input noise active at prediction time.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().numpy().astype(np.float64)


@torch.no_grad()
def simple_net(net: nn.Module, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Refactor_snn cell 9: `mu, var = model(tensor_x_test)`; one pass, S = 1."""
    mu, var = net(x)
    return _np(mu).reshape(1, -1), _np(var).reshape(1, -1)


@torch.no_grad()
def deep_operator_net(
    net: nn.Module, x: torch.Tensor, model_samples: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Refactor_donn cell 9: `for m in range(modelSamples): mu, var = model(tensor_x_test)`."""
    mus, vars_ = [], []
    for _ in range(model_samples):
        mu, var = net(x)
        mus.append(mu)
        vars_.append(var)
    return _np(torch.stack(mus)).reshape(model_samples, -1), _np(torch.stack(vars_)).reshape(
        model_samples, -1
    )


@torch.no_grad()
def deep_ensemble(members: list[nn.Module], x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Refactor_denn cell 10: `for m in model: mu, var = m(tensor_x_test)`; S = 5 members."""
    mus, vars_ = [], []
    for m in members:
        mu, var = m(x)
        mus.append(mu)
        vars_.append(var)
    return _np(torch.stack(mus)).reshape(len(members), -1), _np(torch.stack(vars_)).reshape(
        len(members), -1
    )


@torch.no_grad()
def bayesian_net(net: nn.Module, x: torch.Tensor, samples: int = 500) -> tuple[np.ndarray, None]:
    """Refactor_bnn cell 11: `preds = [model(tensor_x_test) for i in range(samples)]`, S = 500."""
    preds = torch.stack([net(x) for _ in range(samples)])
    return _np(preds).reshape(samples, -1), None


@torch.no_grad()
def mc_dropout(net: nn.Module, x: torch.Tensor, samples: int = 50) -> tuple[np.ndarray, None]:
    """Refactor_mcdnn cell 10: 50 forward passes with dropout active (training mode)."""
    preds = torch.stack([net(x) for _ in range(samples)])
    return _np(preds).reshape(samples, -1), None
