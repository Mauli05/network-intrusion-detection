"""Models: XGBoost multi-class classifier + autoencoder anomaly detector + alert engine."""
from __future__ import annotations

from dataclasses import dataclass, field

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from . import config


def train_classifier(X: pd.DataFrame, y: np.ndarray, n_estimators: int = 300) -> xgb.XGBClassifier:
    """Gradient-boosted trees with balanced sample weights (handles class imbalance)."""
    model = xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=8, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8,
        tree_method="hist", n_jobs=-1, eval_metric="mlogloss", random_state=config.RANDOM_STATE,
    )
    model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return model


def _signed_log(X: np.ndarray) -> np.ndarray:
    """Network features are extremely heavy-tailed; compress them before the neural net."""
    return np.sign(X) * np.log1p(np.abs(X))


class FlowAutoencoder:
    """Autoencoder trained ONLY on benign traffic.

    Implemented with scikit-learn's MLPRegressor (input -> 32 -> 8 -> 32 -> input) so the
    project has no heavy deep-learning dependency. Attacks reconstruct poorly -> high error.
    """

    def __init__(self, hidden=(32, 8, 32), max_iter: int = 120):
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", max_iter=max_iter,
                                early_stopping=True, random_state=config.RANDOM_STATE)
        self.threshold_: float | None = None

    def fit(self, X_benign: pd.DataFrame) -> "FlowAutoencoder":
        Z = self.scaler.fit_transform(_signed_log(X_benign.to_numpy(dtype=float)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.net.fit(Z, Z)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Mean squared reconstruction error per flow (higher = more anomalous)."""
        Z = self.scaler.transform(_signed_log(X.to_numpy(dtype=float)))
        return ((self.net.predict(Z) - Z) ** 2).mean(axis=1)

    def calibrate(self, X_benign_val: pd.DataFrame, percentile: float = config.ANOMALY_PERCENTILE) -> float:
        """Set the alert threshold on held-out BENIGN data (controls the false-positive rate)."""
        self.threshold_ = float(np.percentile(self.score(X_benign_val), percentile))
        return self.threshold_


@dataclass
class AlertEngine:
    """Combines classifier and anomaly detector into analyst-facing alerts."""

    encoder: LabelEncoder
    confidence: float = config.CLASSIFIER_ALERT_CONFIDENCE
    benign_label: str = config.BENIGN
    severities: dict = field(default_factory=lambda: {
        "DDoS": "high", "DoS": "high", "Infiltration": "critical", "Bot": "critical",
        "Brute Force": "medium", "Web Attack": "medium", "PortScan": "low", "Unknown anomaly": "medium",
    })

    def decide(self, proba: np.ndarray, anomaly: np.ndarray, threshold: float) -> pd.DataFrame:
        labels = self.encoder.classes_[proba.argmax(axis=1)]
        conf = proba.max(axis=1)
        out = pd.DataFrame({"predicted_label": labels, "confidence": conf.round(4),
                            "anomaly_score": anomaly.round(5)})
        is_attack = (labels != self.benign_label) & (conf >= self.confidence)
        is_anomaly = ~is_attack & (anomaly > threshold)
        out["alert"] = is_attack | is_anomaly
        out["alert_type"] = np.where(is_attack, labels, np.where(is_anomaly, "Unknown anomaly", ""))
        out["severity"] = out["alert_type"].map(self.severities).fillna("")
        return out


def explain(model: xgb.XGBClassifier, X: pd.DataFrame, class_idx: np.ndarray, top_n: int = 3) -> list[list[tuple[str, float]]]:
    """Per-row top features (SHAP values computed natively by XGBoost via pred_contribs)."""
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    if contrib.ndim == 3:                      # multi-class: (rows, classes, features + bias)
        contrib = contrib[np.arange(len(X)), class_idx]
    contrib = contrib[:, :-1]                  # drop bias term
    result = []
    for row in contrib:
        idx = np.argsort(-row)[:top_n]
        result.append([(X.columns[i], float(row[i])) for i in idx])
    return result
