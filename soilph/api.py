"""Small prediction service.

GET  /health   -> status and model facts
POST /predict  -> soil pH predicted from family-level relative abundances

Run:  uvicorn soilph.api:app --port 8000
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import clr
from .models import Net

MODEL_DIR = Path(os.environ.get("SOILPH_MODEL_DIR", "results/model"))
app = FastAPI(title="Soil pH from bacterial families", version="0.1.0")


class Sample(BaseModel):
    abundances: dict[str, float] = Field(
        ..., description="Relative abundance per taxon label, as in data/processed/family_table.csv. Missing taxa count as zero."
    )


class Prediction(BaseModel):
    target: str
    ridge: float
    mlp: float
    taxa_used: int
    taxa_ignored: int
    note: str


@lru_cache(maxsize=1)
def load():
    spec = json.loads((MODEL_DIR / "model.json").read_text())
    net = Net(len(spec["taxa"]), spec["mlp"]["hidden"], spec["mlp"]["dropout"])
    net.load_state_dict(torch.load(MODEL_DIR / "mlp.pt", map_location="cpu"))
    net.eval()
    return spec, net


@app.get("/health")
def health() -> dict:
    spec, _ = load()
    return {"status": "ok", "target": spec["target"], "taxa": len(spec["taxa"]), "training_samples": spec["n_training_samples"]}


@app.post("/predict", response_model=Prediction)
def predict(sample: Sample) -> Prediction:
    spec, net = load()
    if any(v < 0 for v in sample.abundances.values()):
        raise HTTPException(422, "abundances must not be negative")
    total = sum(sample.abundances.values())
    if total <= 0:
        raise HTTPException(422, "abundances sum to zero")
    known = set(spec["taxa"])
    x = np.array([[sample.abundances.get(t, 0.0) / total for t in spec["taxa"]]])
    z = (clr(x, spec["pseudocount"]) - np.array(spec["feature_mean"])) / np.array(spec["feature_std"])
    ridge = float((z @ np.array(spec["ridge_coef"]))[0] + spec["ridge_intercept"])
    with torch.no_grad():
        mlp = float(net(torch.tensor(z, dtype=torch.float32))[0]) * spec["mlp"]["y_std"] + spec["mlp"]["y_mean"]
    lo, hi = spec["training_range"]
    note = "ok" if lo <= ridge <= hi else "prediction is outside the range seen in training; treat with caution"
    used = sum(1 for t in sample.abundances if t in known)
    return Prediction(target=spec["target"], ridge=round(ridge, 3), mlp=round(mlp, 3), taxa_used=used, taxa_ignored=len(sample.abundances) - used, note=note)
