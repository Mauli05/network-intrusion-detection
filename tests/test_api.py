"""API contract tests (uses the model trained by `python -m src.train`, trains it if missing)."""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from src import config


def test_api_predict():
    if not config.BUNDLE_PATH.exists():
        from src.train import run
        run(str(config.DATA_SAMPLE), n_estimators=60, top_k=20)
    from api.main import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    rows = pd.read_csv(config.DATA_SAMPLE / "Friday-WorkingHours-Afternoon.pcap_ISCX.csv", nrows=5)
    rows.columns = rows.columns.str.strip()
    payload = {"flows": rows.drop(columns=["Label"]).astype(str).to_dict(orient="records")}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n"] == 5 and len(body["results"]) == 5
    assert client.post("/predict", json={"flows": []}).status_code == 400
