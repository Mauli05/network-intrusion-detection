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
    """Load a trained bundle and score new flows.

    Wraps the classifier, label encoder, feature list, autoencoder, threshold
    and alert engine saved by ``src.train`` into a single object usable from
    the CLI, the FastAPI service and the Streamlit dashboard.
    """
    def __init__(self, bundle_path: str | Path = config.BUNDLE_PATH):
        """Load the joblib bundle written by ``src.train``.

        Args:
            bundle_path: Path to ``nids_bundle.joblib``.
        """
        b = joblib.load(bundle_path)
        self.clf, self.enc, self.features = b["classifier"], b["encoder"], b["features"]
        self.ae, self.threshold, self.engine = b["autoencoder"], b["threshold"], b["engine"]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert raw CIC-format rows into the feature matrix the model expects.

        Strips whitespace from column names, checks that every required feature
        is present, coerces values to numeric and replaces ``inf`` / NaN with 0.

        Args:
            df: Raw flows (any extra columns are ignored).

        Returns:
            DataFrame containing exactly the model's feature columns.

        Raises:
            ValueError: If required feature columns are missing.
        """
        df = df.rename(columns=lambda c: str(c).strip())
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"input is missing required feature columns: {missing[:5]}...")
        X = df[self.features].apply(pd.to_numeric, errors="coerce")
        return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def predict(self, df: pd.DataFrame, explain_top: int = 3, with_reasons: bool = True) -> pd.DataFrame:
        """Score flows and return one alert row per flow.

        Args:
            df: Raw flows.
            explain_top: Number of SHAP features listed per flow.
            with_reasons: If ``True`` add a ``top_features`` column such as
                ``"Flow Duration (+1.23); Bwd Packets/s (-0.45)"``.

        Returns:
            :meth:`AlertEngine.decide` output, plus ``top_features`` when requested
            and the identifier columns (Source IP, Destination IP, Destination Port,
            Timestamp) copied from the input when present, inserted at the front.
        """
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
        """Score a single flow given as a dict (used by the REST API).

        Args:
            flow: Mapping of feature name -> value.

        Returns:
            The single prediction row as a plain dict.
        """
        return self.predict(pd.DataFrame([flow])).iloc[0].to_dict()


def aggregate_alerts(pred: pd.DataFrame, window: str = "5min") -> pd.DataFrame:
    """Collapse per-flow alerts into one incident per (source IP, alert type, time window).

    Args:
        pred: Output of :meth:`NIDSPredictor.predict`; must contain ``alert``
            and, to be useful, ``Source IP`` and optionally ``Timestamp``.
        window: Pandas offset string used to bucket ``Timestamp`` (e.g. ``"5min"``).

    Returns:
        DataFrame with ``flows`` (alert count), ``max_confidence`` and
        ``severity`` per incident, sorted by ``flows`` descending. Returns the
        (empty) input unchanged if there are no alerts or no ``Source IP``.
    """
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
    """Command-line entry point: score a CSV, write per-flow predictions and print the top aggregated incidents."""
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
