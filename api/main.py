"""REST API for real-time flow scoring.

Run:   uvicorn api.main:app --host 0.0.0.0 --port 8000
Docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.predict import NIDSPredictor  # noqa: E402

app = FastAPI(title="NIDS Scoring API", version="1.0.0",
              description="Scores network flows (CIC-IDS2017 feature format) and returns explainable alerts.")
_predictor: NIDSPredictor | None = None


def get_predictor() -> NIDSPredictor:
    global _predictor
    if _predictor is None:
        if not config.BUNDLE_PATH.exists():
            raise HTTPException(503, "Model not trained yet. Run: python -m src.train")
        _predictor = NIDSPredictor(config.BUNDLE_PATH)
    return _predictor


class FlowBatch(BaseModel):
    flows: list[dict] = Field(..., description="List of flows; keys are CIC-IDS2017 feature names")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": config.BUNDLE_PATH.exists()}


@app.get("/features")
def features() -> dict:
    return {"features": get_predictor().features}


@app.post("/predict")
def predict(batch: FlowBatch) -> dict:
    if not batch.flows:
        raise HTTPException(400, "flows must not be empty")
    try:
        out = get_predictor().predict(pd.DataFrame(batch.flows))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"n": len(out), "alerts": int(out["alert"].sum()), "results": out.to_dict(orient="records")}
