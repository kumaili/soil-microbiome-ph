import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy():
    """A small synthetic dataset: 3 studies, 30 sites, 4 samples per site, pH driven by two taxa."""
    rng = np.random.default_rng(1)
    rows, meta = [], []
    for site in range(30):
        study = ["A", "B", "C"][site % 3]
        ph = float(np.round(rng.uniform(4.5, 8.0), 1))
        lon, lat = site * 3.0, (site % 5) * 4.0
        for rep in range(4):
            base = rng.gamma(2.0, 1.0, size=12)
            base[0] *= np.exp(1.2 * (ph - 6))      # increases with pH
            base[1] *= np.exp(-1.2 * (ph - 6))     # decreases with pH
            base[11] = 0.0 if site % 4 else base[11]  # a rare taxon
            rows.append(base / base.sum())
            meta.append({"sample_id": f"s{site}_{rep}", "lon": lon + rng.normal(0, 0.01), "lat": lat,
                         "study": study, "PH": ph, "ORC": float(site)})
    meta = pd.DataFrame(meta).set_index("sample_id")
    table = pd.DataFrame(rows, index=meta.index, columns=[f"p__X;f__T{i}" for i in range(12)])
    cfg = {"target": "PH", "seed": 1, "prevalence": 0.3, "pseudocount": 1e-5, "n_folds": 5, "grid_degrees": 1.0,
           "models": ["mean", "study_mean", "ridge", "mlp"], "schemes": ["random", "block", "study"],
           "mlp": {"hidden": [8], "dropout": 0.0, "lr": 0.01, "weight_decay": 1e-4, "max_epochs": 60, "patience": 10},
           "random_forest": {"n_estimators": 20}, "permutations": 5}
    return table, meta, cfg
