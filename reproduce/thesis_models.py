"""The five architectures exactly as the notebooks define them (ADR-0002: unchanged).

Each class is a verbatim port of the notebook's model cell. The only edit is in the Bayesian
network, whose forward pass printed its hidden activations on every call (`print(x_)`,
Refactor_bnn.ipynb cell 9); the print changes no number and is dropped (MISSION REPRO-4, expected
deviation).

Model          Notebook cell            Hidden   Output
SimpleNet      Refactor_snn.ipynb 8     60       mean and noise variance (exp of a linear head)
DeepONet       Refactor_donn.ipynb 8    35       mean and noise variance; a fresh N(0, 1) noise
                                                 vector multiplies the hidden features on every call
MCDO           Refactor_mcdnn.ipynb 9   61       mean only; dropout p = 0.1 kept on at test time
BayesianNetwork Refactor_bnn.ipynb 9    29       mean only; three BayesianLinear layers (blitz)
Deep ensemble  Refactor_denn.ipynb 11   5 x 60   five SimpleNets trained side by side
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleNet(nn.Module):
    """Refactor_snn.ipynb cell 8 (and the deep ensemble's member, Refactor_denn.ipynb cell 9)."""

    def __init__(self):
        super(SimpleNet, self).__init__()  # noqa: UP008 - as the notebook wrote it
        hidden_size = 60

        # We only have 1 input feature
        self.fc1 = nn.Linear(1, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.mu = nn.Linear(hidden_size, 1)
        self.var = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        mu = self.mu(h)
        # Exponential activation to enforce positive var
        var = torch.exp(self.var(h))
        return mu, var


class DeepONet(nn.Module):
    """Refactor_donn.ipynb cell 8."""

    def __init__(self):
        super(DeepONet, self).__init__()  # noqa: UP008 - as the notebook wrote it
        self.hidden_size = 35

        # We only have 1 input feature
        self.b1 = nn.Linear(1, self.hidden_size)
        self.b2 = nn.Linear(self.hidden_size, self.hidden_size)

        self.t1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.t2 = nn.Linear(self.hidden_size, self.hidden_size)

        self.mu = nn.Linear(self.hidden_size, 1)
        self.var = nn.Linear(self.hidden_size, 1)

    def forward(self, x):
        h = torch.tanh(self.b1(x))
        h = torch.tanh(self.b2(h))

        input_noise = torch.normal(0, 1, size=(x.shape[0], self.hidden_size))

        t = torch.tanh(self.t1(input_noise))
        t = torch.tanh(self.t2(t))
        prod = torch.multiply(t, h)

        mu = self.mu(prod)
        # Exponential activation to enforce positive var
        var = torch.exp(self.var(prod))
        return mu, var


class MCDO(nn.Module):
    """Refactor_mcdnn.ipynb cell 9."""

    def __init__(self):
        super(MCDO, self).__init__()  # noqa: UP008 - as the notebook wrote it
        hidden_size = 61

        # We only have 1 input feature
        self.fc1 = nn.Linear(1, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x):
        h = self.dropout(torch.relu(self.fc1(x)))
        h = self.dropout(torch.relu(self.fc2(h)))
        out = self.out(h)
        return out


def make_bayesian_network() -> nn.Module:
    """Refactor_bnn.ipynb cell 9, minus the print in forward. blitz is imported here, not at the
    top, so the other four models work without it."""
    from blitz.modules import BayesianLinear
    from blitz.utils import variational_estimator

    @variational_estimator
    class BayesianNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            hidden_size = 29
            self.blinear1 = BayesianLinear(1, hidden_size, prior_sigma_1=1)
            self.blinear2 = BayesianLinear(hidden_size, hidden_size, prior_sigma_1=1)
            self.blinear3 = BayesianLinear(hidden_size, 1, prior_sigma_1=1)

        def forward(self, x):
            x_ = torch.relu(self.blinear1(x))
            x_ = torch.relu(self.blinear2(x_))
            return self.blinear3(x_)

    return BayesianNetwork()


def make_deep_ensemble(num_models: int = 5) -> list[nn.Module]:
    """Refactor_denn.ipynb cell 11: `deep_ensemble = [SimpleNet() for i in range(num_models)]`."""
    return [SimpleNet() for _ in range(num_models)]


def parameter_count(model: nn.Module | list[nn.Module]) -> int:
    """Trainable parameters; for an ensemble, the sum over its members (ERRATA.md E-8)."""
    members = model if isinstance(model, list) else [model]
    return sum(p.numel() for m in members for p in m.parameters() if p.requires_grad)
