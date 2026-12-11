"""The models that are compared. Every model has fit(x, y, study, groups) and predict(x, study)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from torch import nn


class MeanModel:
    """Predicts the training mean. The floor every model must beat."""

    def fit(self, x, y, study, groups):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x, study):
        return np.full(len(x), self.mean_)


class StudyMeanModel:
    """Predicts the mean of the sample's own study: what you get from knowing only where the data came from."""

    def fit(self, x, y, study, groups):
        self.mean_ = float(np.mean(y))
        self.by_study_ = {s: float(np.mean(y[study == s])) for s in np.unique(study)}
        return self

    def predict(self, x, study):
        return np.array([self.by_study_.get(s, self.mean_) for s in study])


class RidgeModel:
    def __init__(self):
        self.model = RidgeCV(alphas=np.logspace(-2, 4, 25))

    def fit(self, x, y, study, groups):
        self.model.fit(x, y)
        return self

    def predict(self, x, study):
        return self.model.predict(x)


class ForestModel:
    def __init__(self, n_estimators: int, seed: int):
        self.model = RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=-1, min_samples_leaf=2)

    def fit(self, x, y, study, groups):
        self.model.fit(x, y)
        return self

    def predict(self, x, study):
        return self.model.predict(x)


class Net(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        size = n_in
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(dropout)]
            size = h
        layers.append(nn.Linear(size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPModel:
    """Small feed-forward network (PyTorch) with early stopping.

    A fifth of the training groups is held back as a validation set, so early
    stopping never sees samples from the sites it is validated on.
    """

    def __init__(self, hidden, dropout, lr, weight_decay, max_epochs, patience, seed):
        self.hidden, self.dropout, self.lr = list(hidden), dropout, lr
        self.weight_decay, self.max_epochs, self.patience, self.seed = weight_decay, max_epochs, patience, seed

    def fit(self, x, y, study, groups):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        unique = np.unique(groups)
        held = set(rng.choice(unique, size=max(1, len(unique) // 5), replace=False).tolist())
        val = np.array([g in held for g in groups])
        self.y_mean_, self.y_std_ = float(y[~val].mean()), float(y[~val].std() or 1.0)
        xt = torch.tensor(x[~val], dtype=torch.float32)
        yt = torch.tensor((y[~val] - self.y_mean_) / self.y_std_, dtype=torch.float32)
        xv = torch.tensor(x[val], dtype=torch.float32)
        yv = torch.tensor((y[val] - self.y_mean_) / self.y_std_, dtype=torch.float32)

        self.net_ = Net(x.shape[1], self.hidden, self.dropout)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        best, best_state, waited = float("inf"), None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.net_.train()
            order = torch.randperm(len(xt))
            for start in range(0, len(xt), 32):
                idx = order[start : start + 32]
                opt.zero_grad()
                loss_fn(self.net_(xt[idx]), yt[idx]).backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                train_loss = float(loss_fn(self.net_(xt), yt))
                val_loss = float(loss_fn(self.net_(xv), yv))
            self.history_.append((epoch, train_loss, val_loss))
            if val_loss < best - 1e-4:
                best, waited = val_loss, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def predict(self, x, study):
        with torch.no_grad():
            out = self.net_(torch.tensor(x, dtype=torch.float32)).numpy()
        return out * self.y_std_ + self.y_mean_


def make_model(name: str, cfg: dict):
    if name == "mean":
        return MeanModel()
    if name == "study_mean":
        return StudyMeanModel()
    if name == "ridge":
        return RidgeModel()
    if name == "random_forest":
        return ForestModel(cfg["random_forest"]["n_estimators"], cfg["seed"])
    if name == "mlp":
        return MLPModel(seed=cfg["seed"], **cfg["mlp"])
    raise ValueError(f"unknown model: {name}")
