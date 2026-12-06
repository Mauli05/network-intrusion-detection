"""Evaluation utilities: security-relevant metrics and plots.

CLI (evaluate a trained bundle on any CIC-IDS2017-format data):
    python -m src.evaluate --data data/sample --files Friday-WorkingHours-Afternoon.pcap_ISCX.csv
"""
from __future__ import annotations

import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,  # noqa: E402
                             f1_score)

from . import config  # noqa: E402

log = logging.getLogger(__name__)


def classifier_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    """Compute flow-level classification metrics.

    Args:
        y_true: Encoded true family labels.
        y_pred: Encoded predicted family labels.
        classes: Class names in encoder order (index -> name).

    Returns:
        Dict with ``macro_f1``, ``weighted_f1``, ``accuracy``, the per-class
        ``report`` (sklearn ``classification_report`` as a dict) and, when a
        BENIGN class exists, ``false_positive_rate`` (benign flows predicted as
        an attack) and ``attack_detection_rate`` (attack flows not predicted
        benign).
    """
    labels = list(range(len(classes)))
    benign = classes.index(config.BENIGN) if config.BENIGN in classes else None
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "report": classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                        output_dict=True, zero_division=0),
    }
    if benign is not None:
        is_benign = y_true == benign
        out["false_positive_rate"] = float((y_pred[is_benign] != benign).mean()) if is_benign.any() else None
        out["attack_detection_rate"] = float((y_pred[~is_benign] != benign).mean()) if (~is_benign).any() else None
    return out


def alert_metrics(families: pd.Series, alerts: pd.DataFrame) -> dict:
    """Compute metrics at the alert level, i.e. what the SOC actually sees.

    Args:
        families: True family per flow (aligned with ``alerts``).
        alerts: Output of :meth:`AlertEngine.decide`.

    Returns:
        Dict with ``alert_false_positive_rate`` (share of benign flows that
        raised an alert), ``alert_detection_rate`` (share of attack flows that
        raised an alert), ``alerts_per_10k_benign_flows`` and ``per_family``
        (``n``, ``detection_rate`` and ``anomaly_only_rate`` per attack family;
        the latter is the share caught only as "Unknown anomaly").
    """
    benign = families == config.BENIGN
    res = {
        "alert_false_positive_rate": float(alerts.loc[benign.values, "alert"].mean()) if benign.any() else None,
        "alert_detection_rate": float(alerts.loc[~benign.values, "alert"].mean()) if (~benign).any() else None,
        "alerts_per_10k_benign_flows": float(alerts.loc[benign.values, "alert"].mean() * 10_000) if benign.any() else None,
    }
    per_family = {}
    for fam in sorted(families[~benign].unique()):
        m = (families == fam).values
        per_family[fam] = {"n": int(m.sum()), "detection_rate": float(alerts.loc[m, "alert"].mean()),
                           "anomaly_only_rate": float((alerts.loc[m, "alert_type"] == "Unknown anomaly").mean())}
    res["per_family"] = per_family
    return res


def plot_confusion(y_true, y_pred, classes, path) -> None:
    """Save a row-normalised confusion matrix as a PNG.

    Args:
        y_true: Encoded true labels.
        y_pred: Encoded predicted labels.
        classes: Class names in encoder order.
        path: Output image path.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title("Normalised confusion matrix (test set)")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_anomaly_hist(scores: np.ndarray, is_benign: np.ndarray, threshold: float, path) -> None:
    """Save a log-scale histogram of autoencoder scores for benign vs attack flows.

    The calibrated threshold is drawn as a dashed red line so the separation
    between the two distributions (and the false-positive budget) is visible.

    Args:
        scores: Reconstruction error per flow.
        is_benign: Boolean mask, ``True`` for benign flows.
        threshold: Calibrated anomaly threshold.
        path: Output image path.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(np.log10(max(scores.min(), 1e-6)), np.log10(scores.max() + 1e-9), 60)
    ax.hist(scores[is_benign], bins=bins, alpha=0.6, label="benign")
    ax.hist(scores[~is_benign], bins=bins, alpha=0.6, label="attack")
    ax.axvline(threshold, color="red", ls="--", label="threshold")
    ax.set_xscale("log")
    ax.set_xlabel("autoencoder reconstruction error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Command-line entry point: score labelled CSVs with a saved bundle and print alert metrics as JSON."""
    from .data import clean, load_flows
    from .predict import NIDSPredictor

    ap = argparse.ArgumentParser(description="Evaluate a trained NIDS bundle on labelled data")
    ap.add_argument("--data", default=str(config.DATA_SAMPLE))
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--bundle", default=str(config.BUNDLE_PATH))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    pred = NIDSPredictor(args.bundle)
    df = clean(load_flows(args.data, args.files))
    alerts = pred.predict(df, with_reasons=False)
    res = alert_metrics(df["Family"].reset_index(drop=True), alerts)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
