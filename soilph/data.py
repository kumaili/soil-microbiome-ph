"""Loading, feature transforms and spatial grouping."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_config(path: str | Path = "config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_tables(table_csv: str | Path, samples_csv: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = pd.read_csv(table_csv, index_col=0)
    table.index = table.index.astype(str)
    meta = pd.read_csv(samples_csv).rename(columns={"#SampleID": "sample_id"})
    meta["sample_id"] = meta["sample_id"].astype(str)
    meta = meta.set_index("sample_id").loc[table.index]
    return table, meta


def clr(x: np.ndarray, pseudocount: float) -> np.ndarray:
    """Centred log-ratio transform of compositions (rows)."""
    logx = np.log(x + pseudocount)
    return logx - logx.mean(axis=1, keepdims=True)


class Preprocessor:
    """Prevalence filter, CLR and standardisation, fitted on training samples only."""

    def __init__(self, prevalence: float, pseudocount: float):
        self.prevalence = prevalence
        self.pseudocount = pseudocount

    def fit(self, x: np.ndarray) -> "Preprocessor":
        self.keep_ = (x > 0).mean(axis=0) >= self.prevalence
        z = clr(x[:, self.keep_], self.pseudocount)
        self.mean_ = z.mean(axis=0)
        self.std_ = z.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = clr(x[:, self.keep_], self.pseudocount)
        return (z - self.mean_) / self.std_


def spatial_groups(meta: pd.DataFrame, target: str, grid_degrees: float = 1.0) -> np.ndarray:
    """Group samples that must stay on the same side of a train/test split.

    Two samples share a group if they fall in the same grid cell, or if they
    come from the same study and carry the identical site-level values of the
    target and of soil organic carbon (these values come from maps, so nearby
    samples share them exactly). Groups are the connected components.
    """
    n = len(meta)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union_by(keys) -> None:
        first: dict = {}
        for i, key in enumerate(keys):
            if key in first:
                a, b = find(i), find(first[key])
                if a != b:
                    parent[a] = b
            else:
                first[key] = i

    cell = zip(np.floor(meta["lon"] / grid_degrees), np.floor(meta["lat"] / grid_degrees))
    union_by(list(cell))
    other = "ORC" if target != "ORC" else "PH"
    union_by(list(zip(meta["study"], meta[target].round(6), meta[other].round(6))))
    roots = np.array([find(i) for i in range(n)])
    _, groups = np.unique(roots, return_inverse=True)
    return groups
