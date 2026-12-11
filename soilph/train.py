"""Fit the final models on all samples and save what the prediction service needs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import Preprocessor, load_config, load_tables, spatial_groups
from .models import MLPModel, RidgeModel


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--outdir", type=Path, required=True)
    a = p.parse_args()
    cfg = load_config(a.config)
    table, meta = load_tables(a.table, a.samples)
    x_all = table.to_numpy(dtype=np.float64)
    y = meta[cfg["target"]].to_numpy(dtype=np.float64)
    study = meta["study"].to_numpy()
    groups = spatial_groups(meta, cfg["target"], cfg["grid_degrees"])

    prep = Preprocessor(cfg["prevalence"], cfg["pseudocount"]).fit(x_all)
    x = prep.transform(x_all)
    ridge = RidgeModel().fit(x, y, study, groups)
    mlp = MLPModel(seed=cfg["seed"], **cfg["mlp"]).fit(x, y, study, groups)

    a.outdir.mkdir(parents=True, exist_ok=True)
    torch.save(mlp.net_.state_dict(), a.outdir / "mlp.pt")
    taxa = table.columns[prep.keep_].tolist()
    ridge_coef = ridge.model.coef_
    (a.outdir / "model.json").write_text(
        json.dumps(
            {
                "target": cfg["target"],
                "taxa": taxa,
                "pseudocount": cfg["pseudocount"],
                "feature_mean": prep.mean_.tolist(),
                "feature_std": prep.std_.tolist(),
                "ridge_coef": ridge_coef.tolist(),
                "ridge_intercept": float(ridge.model.intercept_),
                "ridge_alpha": float(ridge.model.alpha_),
                "mlp": {"hidden": cfg["mlp"]["hidden"], "dropout": cfg["mlp"]["dropout"], "y_mean": mlp.y_mean_, "y_std": mlp.y_std_},
                "training_range": [float(y.min()), float(y.max())],
                "n_training_samples": int(len(y)),
            }
        )
    )
    (a.outdir / "mlp_history.json").write_text(json.dumps(mlp.history_))
    order = np.argsort(ridge_coef)
    top = [{"taxon": taxa[i], "coef": float(ridge_coef[i])} for i in list(order[:12]) + list(order[-12:])]
    (a.outdir / "ridge_top_taxa.json").write_text(json.dumps(top, indent=1))
    print(f"saved model on {len(taxa)} taxa to {a.outdir}")


if __name__ == "__main__":
    main()
