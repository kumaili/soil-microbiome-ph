"""Permutation test for the ridge model under spatially blocked cross-validation.

The target is a site-level value, so shuffling it between single samples would
break the link between neighbours and make the null too easy to beat. Here the
group means of the target are shuffled between spatial groups instead: every
sample keeps its neighbours, but the groups swap targets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from .cv import scores
from .data import Preprocessor, load_config, load_tables, spatial_groups
from .models import RidgeModel


def blocked_r2(x_all, y, study, groups, cfg) -> float:
    pred = np.empty(len(y))
    splitter = GroupKFold(cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    for train, test in splitter.split(x_all, groups=groups):
        prep = Preprocessor(cfg["prevalence"], cfg["pseudocount"]).fit(x_all[train])
        model = RidgeModel().fit(prep.transform(x_all[train]), y[train], study[train], groups[train])
        pred[test] = model.predict(prep.transform(x_all[test]), study[test])
    return scores(y, pred)["r2"]


def permutation_test(table, meta, cfg) -> dict:
    x_all = table.to_numpy(dtype=np.float64)
    study = meta["study"].to_numpy()
    groups = spatial_groups(meta, cfg["target"], cfg["grid_degrees"])
    y = meta[cfg["target"]].to_numpy(dtype=np.float64)
    group_mean = np.array([y[groups == g].mean() for g in range(groups.max() + 1)])
    y_group = group_mean[groups]  # observed and permuted runs both use group means
    observed = blocked_r2(x_all, y_group, study, groups, cfg)
    rng = np.random.default_rng(cfg["seed"])
    null = [blocked_r2(x_all, rng.permutation(group_mean)[groups], study, groups, cfg) for _ in range(cfg["permutations"])]
    null = np.array(null)
    return {
        "observed_r2": observed,
        "null_r2": null.round(5).tolist(),
        "null_mean": float(null.mean()),
        "null_max": float(null.max()),
        "p_value": float((1 + (null >= observed).sum()) / (1 + len(null))),
        "n_permutations": int(len(null)),
        "n_groups": int(groups.max() + 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = load_config(a.config)
    table, meta = load_tables(a.table, a.samples)
    result = permutation_test(table, meta, cfg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "null_r2"})


if __name__ == "__main__":
    main()
