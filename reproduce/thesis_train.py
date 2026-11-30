"""The five training loops as the notebooks ran them, quirks included.

Every loop is a port of its notebook cell with the plotting removed and the seed made explicit.
The metrics returned are the ones the notebooks recorded, computed the way they computed them:

* `train_loss` and `mse_train` come from the LAST MINI-BATCH of the last epoch, not from the
  whole training set (the notebooks keep the loop variable; ERRATA.md "under verification", now
  verified in the code: Refactor_donn cell 10, `return loss, ... mse_train`).
* `test_loss` and `mse_test` come from the last epoch whose number is divisible by 10, that is
  epoch 140 of 0..149, while the model that is evaluated for coverage is the one after epoch 149
  (same cell: `if epoch % 10 == 0`). Also verified in the code.
* The deep ensemble's `mse_train` and `mse_test` use the LAST MEMBER's mean only
  (Refactor_denn cell 11: `mu` is the loop variable of the member loop). Verified in the code.
* The MC dropout "test loss" is the last TRAINING loss: the test loop computes an averaged
  prediction `out` and never uses it (Refactor_mcdnn cell 11; ERRATA.md E-7).

None of these affect the coverage numbers, which come from `thesis_predict` and `sigma`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

NUM_EPOCHS, LEARNING_RATE = 150, 0.001  # cell 10 defaults, used by every notebook


@dataclass(frozen=True)
class TrainingRecord:
    """What a notebook's `train_and_evaluate_net` returned, minus the model and the coverage."""

    train_loss: float
    test_loss: float
    mse_train: float | None  # None for the two models that do not record MSE
    mse_test: float | None


def train_gaussian_net(
    net: nn.Module, train_loader: DataLoader, test_loader: DataLoader
) -> TrainingRecord:
    """Refactor_snn / Refactor_donn cell 10: Gaussian negative log-likelihood, Adam, 150 epochs."""
    criterion = torch.nn.GaussianNLLLoss(eps=1e-02)
    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    net.train()
    test_loss = test_mse = float("nan")
    for epoch in range(NUM_EPOCHS):
        for batch in train_loader:
            x, y = batch[0], batch[1]
            optimizer.zero_grad()
            mu, var = net(x)
            loss = criterion(mu, y, var)
            loss.backward()
            optimizer.step()
            mse_train = nn.MSELoss()(mu, y)
        if epoch % 10 == 0:
            all_test_losses, all_mse_test = [], []
            for batch in test_loader:
                x, y = batch[0], batch[1]
                mu, var = net(x)
                all_test_losses.append(criterion(mu, y, var).item())
                all_mse_test.append(nn.MSELoss()(mu, y).item())
            test_loss = sum(all_test_losses) / len(all_test_losses)
            test_mse = sum(all_mse_test) / len(all_mse_test)
    return TrainingRecord(loss.item(), test_loss, mse_train.item(), test_mse)


def train_deep_ensemble(
    members: list[nn.Module], train_loader: DataLoader, test_loader: DataLoader
) -> TrainingRecord:
    """Refactor_denn cell 11: five SimpleNets, each with its own Adam, trained on the same batches.

    The test loop calls `optimizers[i].step()` with no gradients; Adam skips parameters whose
    gradient is None, so the call changes nothing (kept so the port matches the notebook).
    """
    criterion = torch.nn.GaussianNLLLoss(eps=1e-02)
    optimizers = [optim.Adam(m.parameters(), lr=0.001) for m in members]
    test_loss = test_mse = float("nan")
    for epoch in range(NUM_EPOCHS):
        for batch in train_loader:
            x, y = batch[0], batch[1]
            losses = []
            for i, model in enumerate(members):
                optimizers[i].zero_grad()
                mu, var = model(x)
                loss = criterion(mu, y, var)
                loss.backward()
                optimizers[i].step()
                mse_train = nn.MSELoss()(mu, y)
                losses.append(loss.item())
            loss = sum(losses) / len(losses)
        if epoch % 10 == 0:
            all_test_losses, all_mse_test = [], []
            for batch in test_loader:
                x, y = batch[0], batch[1]
                test_losses = []
                for i, model in enumerate(members):
                    optimizers[i].zero_grad()
                    mu, var = model(x)
                    test_losses.append(criterion(mu, y, var).item())
                    optimizers[i].step()  # no-op: no backward was run, every gradient is None
                all_test_losses.append(sum(test_losses) / len(test_losses))
                all_mse_test.append(nn.MSELoss()(mu, y).item())  # `mu` is the last member's
            test_loss = sum(all_test_losses) / len(all_test_losses)
            test_mse = sum(all_mse_test) / len(all_mse_test)
    return TrainingRecord(loss, test_loss, mse_train.item(), test_mse)


def train_bayesian_net(
    net: nn.Module, train_loader: DataLoader, test_loader: DataLoader, n_train: int, n_test: int
) -> TrainingRecord:
    """Refactor_bnn cell 12: blitz's sample_elbo with an MSE data term; no noise output."""
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    net.train()
    test_loss = float("nan")
    for epoch in range(NUM_EPOCHS):
        for batch in train_loader:
            x, y = batch[0], batch[1]
            optimizer.zero_grad()
            loss = net.sample_elbo(
                inputs=x,
                labels=y,
                criterion=criterion,
                sample_nbr=1,
                complexity_cost_weight=0.01 / n_train,
            )
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0:
            all_test_losses = []
            for batch in test_loader:
                x, y = batch[0], batch[1]
                elbo = net.sample_elbo(
                    inputs=x,
                    labels=y,
                    criterion=criterion,
                    sample_nbr=3,
                    complexity_cost_weight=0.01 / n_test,
                )
                all_test_losses.append(elbo.item())
            test_loss = sum(all_test_losses) / len(all_test_losses)
    return TrainingRecord(loss.item(), test_loss, None, None)


def train_mc_dropout(
    net: nn.Module, train_loader: DataLoader, test_loader: DataLoader
) -> TrainingRecord:
    """Refactor_mcdnn cell 11: MSE training; its 'test loss' is the training loss (E-7)."""
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    net.train()
    test_loss = float("nan")
    for epoch in range(NUM_EPOCHS):
        for batch in train_loader:
            x, y = batch[0], batch[1]
            optimizer.zero_grad()
            out = net(x)
            loss = criterion(y, out)
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0:
            all_test_losses = []
            for batch in test_loader:
                x, y = batch[0], batch[1]
                outs = []
                for _ in range(10):
                    net.train()
                    outs.append(net(x))
                out = sum(outs) / len(outs)  # computed and never used, as in the notebook
                all_test_losses.append(loss.item())  # the last TRAINING batch loss (E-7)
            test_loss = sum(all_test_losses) / len(all_test_losses)
    return TrainingRecord(loss.item(), test_loss, None, None)
