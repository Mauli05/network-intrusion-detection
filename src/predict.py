"""Inference: score new flows and produce explainable alerts.

    python -m src.predict --input data/sample/Friday-WorkingHours-Afternoon.pcap_ISCX.csv \
                          --output reports/predictions.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .models import explain

log = logging.getLogger(__name__)


class NIDSPredictor:
    def __init__(self, bundle_path: str | Path = config.BUNDLE_PATH):
        b = joblib.load(bundle_path)
        self.clf, self.enc, self.features = b["classifier"], b["encoder"], b["features"]
        self.ae, self.threshold, self.engine = b["autoencoder"], b["threshold"], b["engine"]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Accept raw CIC rows (with leading spaces / inf / NaN) and return the model's feature matrix."""
        df = df.rename(columns=lambda c: str(c).strip())
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"input is missing required feature columns: {missing[:5]}...")
        X = df[self.features].apply(pd.to_numeric, errors="coerce")
        return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def predict(self, df: pd.DataFrame, explain_top: int = 3, with_reasons: bool = True) -> pd.DataFrame:
        X = self.prepare(df)
        proba = self.clf.predict_proba(X)
        out = self.engine.decide(proba, self.ae.score(X), self.threshold)
        if with_reasons:
            reasons = explain(self.clf, X, proba.argmax(1), explain_top)
            out["top_features"] = ["; ".join(f"{f} ({v:+.2f})" for f, v in r) for r in reasons]
        src = df.rename(columns=lambda c: str(c).strip())
        for col in ("Timestamp", "Destination Port", "Destination IP", "Source IP"):  # inserted at 0 -> reversed
            if col in src.columns:
                out.insert(0, col, src[col].to_numpy())
        return out

    def predict_one(self, flow: dict) -> dict:
        return self.predict(pd.DataFrame([flow])).iloc[0].to_dict()


def aggregate_alerts(pred: pd.DataFrame, window: str = "5min") -> pd.DataFrame:
    """One alert per (source IP, alert type, time window) instead of one per flow."""
    a = pred[pred["alert"]].copy()
    if a.empty or "Source IP" not in a.columns:
        return a
    if "Timestamp" in a.columns:
        a["window"] = pd.to_datetime(a["Timestamp"], errors="coerce").dt.floor(window)
        keys = ["Source IP", "alert_type", "window"]
    else:
        keys = ["Source IP", "alert_type"]
    return (a.groupby(keys).agg(flows=("alert", "size"), max_confidence=("confidence", "max"),
                                severity=("severity", "first"))
             .reset_index().sort_values("flows", ascending=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Score flows with the trained NIDS model")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=str(config.REPORTS_DIR / "predictions.csv"))
    ap.add_argument("--bundle", default=str(config.BUNDLE_PATH))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = pd.read_csv(args.input, low_memory=False)
    pred = NIDSPredictor(args.bundle).predict(df)
    pred.to_csv(args.output, index=False)
    agg = aggregate_alerts(pred)
    log.info("%d flows scored, %d alerts (%d aggregated incidents) -> %s",
             len(pred), int(pred["alert"].sum()), len(agg), args.output)
    print(agg.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
