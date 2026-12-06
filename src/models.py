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
    """Train the supervised multi-class XGBoost attack classifier.

    Uses histogram tree building and ``compute_sample_weight("balanced")`` so
    rare attack families are not drowned out by BENIGN traffic.

    Args:
        X: Selected feature matrix of the training split.
        y: Integer-encoded family labels (from ``LabelEncoder``).
        n_estimators: Number of boosting rounds.

    Returns:
        Fitted ``xgb.XGBClassifier``.
    """
    model = xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=8, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8,
        tree_method="hist", n_jobs=-1, eval_metric="mlogloss", random_state=config.RANDOM_STATE,
    )
    model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return model


def _signed_log(X: np.ndarray) -> np.ndarray:
    """Compress heavy-tailed network features with a sign-preserving log1p.

    ``sign(x) * log1p(|x|)`` keeps zero at zero, preserves the sign of negative
    values and squashes very large byte/packet counts so the autoencoder's MLP
    trains stably.

    Args:
        X: Raw numeric feature matrix.

    Returns:
        Transformed array of the same shape.
    """
    return np.sign(X) * np.log1p(np.abs(X))


class FlowAutoencoder:
    """Anomaly detector trained ONLY on benign traffic.

    An MLP autoencoder (input -> 32 -> 8 -> 32 -> input) implemented with
    scikit-learn's ``MLPRegressor`` so the project has no deep-learning
    dependency. Benign flows reconstruct well (low error); attacks, including
    families never seen in training, reconstruct poorly (high error).

    Attributes:
        scaler: ``StandardScaler`` fitted on signed-log benign features.
        net: The ``MLPRegressor`` used as the autoencoder.
        threshold_: Reconstruction-error cut-off set by :meth:`calibrate`
            (``None`` until calibrated).
    """

    def __init__(self, hidden=(32, 8, 32), max_iter: int = 120):
        """Create an untrained autoencoder.

        Args:
            hidden: Hidden layer sizes; the middle value is the bottleneck.
            max_iter: Maximum training epochs for the MLP.
        """
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", max_iter=max_iter,
                                early_stopping=True, random_state=config.RANDOM_STATE)
        self.threshold_: float | None = None

    def fit(self, X_benign: pd.DataFrame) -> "FlowAutoencoder":
        """Fit the scaler and the MLP on benign flows only.

        The network is trained to reproduce its own input (``Z -> Z``).
        ``ConvergenceWarning`` is suppressed because early stopping is enabled.

        Args:
            X_benign: Feature matrix containing BENIGN flows only.

        Returns:
            ``self`` to allow chaining.
        """
        Z = self.scaler.fit_transform(_signed_log(X_benign.to_numpy(dtype=float)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.net.fit(Z, Z)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute the anomaly score of each flow.

        Args:
            X: Feature matrix with the same columns used in :meth:`fit`.

        Returns:
            Mean squared reconstruction error per row; higher means more anomalous.
        """
        Z = self.scaler.transform(_signed_log(X.to_numpy(dtype=float)))
        return ((self.net.predict(Z) - Z) ** 2).mean(axis=1)

    def calibrate(self, X_benign_val: pd.DataFrame, percentile: float = config.ANOMALY_PERCENTILE) -> float:
        """Set the alert threshold from held-out BENIGN validation flows.

        The threshold is the given percentile of benign reconstruction errors, so
        ``percentile=99.5`` means roughly 0.5 % of benign flows will be flagged as
        anomalies (the false-positive budget).

        Args:
            X_benign_val: BENIGN flows not used in :meth:`fit`.
            percentile: Percentile of the benign error distribution to use.

        Returns:
            The chosen threshold (also stored in ``threshold_``).
        """
        self.threshold_ = float(np.percentile(self.score(X_benign_val), percentile))
        return self.threshold_


@dataclass
class AlertEngine:
    """Combine classifier output and anomaly score into analyst-facing alerts.

    Decision rule per flow:
        * classifier predicts an attack family with confidence >= ``confidence``
          -> typed alert (``alert_type`` = family, severity from ``severities``);
        * otherwise, if the autoencoder score exceeds the threshold
          -> ``"Unknown anomaly"`` alert (possible zero-day);
        * otherwise -> no alert.

    Attributes:
        encoder: ``LabelEncoder`` that maps class indices back to family names.
        confidence: Minimum classifier probability to raise a typed alert.
        benign_label: Name of the benign class.
        severities: Mapping ``alert_type -> severity`` string.
    """

    encoder: LabelEncoder
    confidence: float = config.CLASSIFIER_ALERT_CONFIDENCE
    benign_label: str = config.BENIGN
    severities: dict = field(default_factory=lambda: {
        "DDoS": "high", "DoS": "high", "Infiltration": "critical", "Bot": "critical",
        "Brute Force": "medium", "Web Attack": "medium", "PortScan": "low", "Unknown anomaly": "medium",
    })

    def decide(self, proba: np.ndarray, anomaly: np.ndarray, threshold: float) -> pd.DataFrame:
        """Turn model outputs into one alert row per flow.

        Args:
            proba: Classifier class probabilities, shape ``(n_flows, n_classes)``.
            anomaly: Autoencoder reconstruction error per flow, shape ``(n_flows,)``.
            threshold: Anomaly threshold from :meth:`FlowAutoencoder.calibrate`.

        Returns:
            DataFrame with columns ``predicted_label``, ``confidence``,
            ``anomaly_score``, ``alert`` (bool), ``alert_type`` and ``severity``.
        """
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
    """Return the top contributing features for each row using SHAP values.

    SHAP contributions are computed natively by XGBoost (``pred_contribs=True``)
    so no extra dependency is needed. For multi-class models the contributions
    of the predicted class (``class_idx``) are used; the bias term is dropped.

    Args:
        model: Fitted ``xgb.XGBClassifier``.
        X: Feature matrix to explain.
        class_idx: Predicted class index per row (``proba.argmax(1)``).
        top_n: Number of features to return per row.

    Returns:
        One list per row of ``(feature_name, shap_value)`` tuples, sorted by
        descending contribution.
    """
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    if contrib.ndim == 3:                      # multi-class: (rows, classes, features + bias)
        contrib = contrib[np.arange(len(X)), class_idx]
    contrib = contrib[:, :-1]                  # drop bias term
    result = []
    for row in contrib:
        idx = np.argsort(-row)[:top_n]
        result.append([(X.columns[i], float(row[i])) for i in idx])
    return result
