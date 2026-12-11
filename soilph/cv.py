"""Cross-validate every model under three ways of splitting the data.

random : ordinary shuffled K-fold. Shown only to expose leakage: samples from
         the same site, with the identical target value, land in train and test.
block  : K-fold over spatial groups, so a test site was never seen in training.
study  : leave one study out. The hardest test: a new lab, new region, new protocol.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

from .data import Preprocessor, load_config, load_tables, spatial_groups
from .models import make_model


def folds(scheme: str, n: int, groups: np.ndarray, study: np.ndarray, cfg: dict):
    if scheme == "random":
        return list(KFold(cfg["n_folds"], shuffle=True, random_state=cfg["seed"]).split(np.zeros(n)))
    if scheme == "block":
        return list(GroupKFold(cfg["n_folds"], shuffle=True, random_state=cfg["seed"]).split(np.zeros(n), groups=groups))
    if scheme == "study":
        return list(LeaveOneGroupOut().split(np.zeros(n), groups=study))
    raise ValueError(f"unknown scheme: {scheme}")


def assert_no_leak(train, test, groups, scheme: str) -> None:
    if scheme != "random":
        shared = set(groups[train]) & set(groups[test])
        if scheme == "block":
            assert not shared, f"spatial groups on both sides of a split: {sorted(shared)[:5]}"


def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    resid = y - pred
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "r2": 1 - float((resid**2).sum()) / ss_tot,
        "rmse": float(np.sqrt((resid**2).mean())),
        "mae": float(np.abs(resid).mean()),
        "spearman": float(spearmanr(y, pred).statistic) if np.ptp(pred) > 0 and np.ptp(y) > 0 else float("nan"),
    }


def cross_validate(table: pd.DataFrame, meta: pd.DataFrame, cfg: dict, scheme: str, model_names: list[str]):
    x_all = table.to_numpy(dtype=np.float64)
    y = meta[cfg["target"]].to_numpy(dtype=np.float64)
    study = meta["study"].to_numpy()
    groups = spatial_groups(meta, cfg["target"], cfg["grid_degrees"])
    pred = {m: np.full(len(y), np.nan) for m in model_names}
    fold_of = np.full(len(y), -1)
    for k, (train, test) in enumerate(folds(scheme, len(y), groups, study, cfg)):
        assert_no_leak(train, test, groups, scheme)
        fold_of[test] = k
        prep = Preprocessor(cfg["prevalence"], cfg["pseudocount"]).fit(x_all[train])
        x_train, x_test = prep.transform(x_all[train]), prep.transform(x_all[test])
        for name in model_names:
            model = make_model(name, cfg).fit(x_train, y[train], study[train], groups[train])
            pred[name][test] = model.predict(x_test, study[test])
    out = pd.DataFrame({"sample_id": table.index, "study": study, "group": groups, "fold": fold_of, "observed": y})
    for name in model_names:
        out[name] = pred[name]
    rows = []
    for name in model_names:
        rows.append({"scheme": scheme, "model": name, "fold": "all", **scores(y, pred[name])})
        for k in np.unique(fold_of):
            sel = fold_of == k
            label = str(study[sel][0]) if scheme == "study" else str(k)
            rows.append({"scheme": scheme, "model": name, "fold": label, **scores(y[sel], pred[name][sel])})
    return out, pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--scheme", required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    a = p.parse_args()
    cfg = load_config(a.config)
    table, meta = load_tables(a.table, a.samples)
    out, metrics = cross_validate(table, meta, cfg, a.scheme, cfg["models"])
    a.predictions.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.predictions, index=False)
    metrics.to_csv(a.metrics, index=False)
    print(metrics[metrics.fold == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
