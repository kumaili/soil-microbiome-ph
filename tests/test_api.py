import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(toy, tmp_path, monkeypatch):
    table, meta, cfg = toy
    table.to_csv(tmp_path / "table.csv")
    meta.reset_index().rename(columns={"sample_id": "#SampleID"}).to_csv(tmp_path / "samples.csv", index=False)
    import yaml
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, "-m", "soilph.train", "--table", str(tmp_path / "table.csv"), "--samples", str(tmp_path / "samples.csv"),
                    "--config", str(tmp_path / "config.yaml"), "--outdir", str(tmp_path / "model")], check=True)
    monkeypatch.setenv("SOILPH_MODEL_DIR", str(tmp_path / "model"))
    import importlib
    import soilph.api as api
    importlib.reload(api)
    return TestClient(api.app), table


def test_health(client):
    c, _ = client
    body = c.get("/health").json()
    assert body["status"] == "ok" and body["target"] == "PH" and body["training_samples"] == 120


def test_predict_moves_in_the_right_direction(client):
    c, table = client
    cols = list(table.columns)
    base = {t: 1.0 for t in cols[:11]}
    alkaline = c.post("/predict", json={"abundances": {**base, cols[0]: 8.0, cols[1]: 0.2}}).json()
    acidic = c.post("/predict", json={"abundances": {**base, cols[0]: 0.2, cols[1]: 8.0}}).json()
    assert alkaline["ridge"] > acidic["ridge"]
    assert alkaline["taxa_ignored"] == 0


def test_predict_rejects_bad_input(client):
    c, _ = client
    assert c.post("/predict", json={"abundances": {"x": -1.0}}).status_code == 422
    assert c.post("/predict", json={"abundances": {}}).status_code == 422
    out = c.post("/predict", json={"abundances": {"not_a_taxon": 1.0}}).json()
    assert out["taxa_used"] == 0 and out["taxa_ignored"] == 1
