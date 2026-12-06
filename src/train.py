"""End-to-end training pipeline.

    python -m src.train                                # train on the bundled sample data
    python -m src.train --data data/raw/CIC-IDS2017    # train on the real dataset
    python -m src.train --split day --test-days Friday # time-based evaluation

Steps: load -> clean -> hold out "zero-day" families -> split -> feature selection ->
XGBoost classifier -> autoencoder (benign only) -> threshold calibration -> evaluation ->
save model bundle + reports.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from . import config
from .data import clean, feature_columns, load_flows
from .evaluate import alert_metrics, classifier_metrics, plot_anomaly_hist, plot_confusion
from .features import select_features
from .models import AlertEngine, FlowAutoencoder, train_classifier

log = logging.getLogger("nids.train")


def split_data(df: pd.DataFrame, mode: str, test_days: list[str], test_size: float = 0.2):
    """Split flows into train and test sets.

    Args:
        df: Cleaned flows with ``Family`` and ``Day`` columns.
        mode: ``"day"`` for a time-based split (test = the given weekdays,
            train = all other days) or ``"stratified"`` for a random split
            stratified on ``Family``.
        test_days: Weekday names used as the test set when ``mode == "day"``.
        test_size: Test fraction for the stratified split.

    Returns:
        ``(train, test)`` DataFrames, both with a fresh RangeIndex.
    """
    if mode == "day":
        test = df[df[config.DAY_COL].isin(test_days)]
        train = df[~df[config.DAY_COL].isin(test_days)]
    else:
        train, test = train_test_split(df, test_size=test_size, stratify=df["Family"],
                                       random_state=config.RANDOM_STATE)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def run(data: str, split: str = "stratified", test_days=("Friday",), holdout=tuple(config.DEFAULT_HOLDOUT_FAMILIES),
        top_k: int = 30, n_estimators: int = 300, nrows: int | None = None, out_bundle=config.BUNDLE_PATH) -> dict:
    """Run the full training pipeline and save the model bundle + reports.

    Steps:
        1. Load and clean the data.
        2. Zero-day simulation: move the ``holdout`` families, and any family
           with fewer than ``config.MIN_CLASS_SAMPLES`` rows, into a separate
           ``zero_day`` set that the classifier never sees.
        3. Split the remaining data into train / validation / test; families
           that only appear in the test days are also treated as zero-day.
        4. Feature selection on the training split.
        5. Train the XGBoost classifier.
        6. Train the autoencoder on BENIGN training flows and calibrate its
           threshold on BENIGN validation flows.
        7. Evaluate on test + zero-day sets (classifier metrics, alert metrics,
           confusion matrix and anomaly histogram plots).
        8. Save ``models/nids_bundle.joblib`` and ``reports/metrics.json``.

    Args:
        data: Folder (or file) with CIC-IDS2017-format CSVs.
        split: ``"stratified"`` or ``"day"`` (see :func:`split_data`).
        test_days: Weekdays used as the test set when ``split == "day"``.
        holdout: Families removed from classifier training (zero-day simulation).
        top_k: Number of features to keep.
        n_estimators: XGBoost boosting rounds.
        nrows: Optional row cap per file for quick experiments.
        out_bundle: Destination path of the joblib bundle.

    Returns:
        Dictionary of metrics that was also written to ``reports/metrics.json``.
    """
    t0 = time.time()
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)

    df = clean(load_flows(data, nrows=nrows))
    log.info("family distribution:\n%s", df["Family"].value_counts().to_string())

    # 1) zero-day simulation: some families never reach the classifier
    zero_day = df[df["Family"].isin(holdout)].reset_index(drop=True)
    known = df[~df["Family"].isin(holdout)]
    counts = known["Family"].value_counts()
    rare = counts[counts < config.MIN_CLASS_SAMPLES].index.tolist()
    if rare:
        log.info("rare families moved to zero-day set: %s", rare)
        zero_day = pd.concat([zero_day, known[known["Family"].isin(rare)]], ignore_index=True)
        known = known[~known["Family"].isin(rare)]

    # 2) split
    train, test = split_data(known, split, list(test_days))
    unseen = sorted(set(test["Family"]) - set(train["Family"]))
    if unseen:  # attacks only present in the test days -> zero-day for the classifier
        zero_day = pd.concat([zero_day, test[test["Family"].isin(unseen)]], ignore_index=True)
        test = test[~test["Family"].isin(unseen)].reset_index(drop=True)
    train, val = train_test_split(train, test_size=0.15, stratify=train["Family"], random_state=config.RANDOM_STATE)
    log.info("rows: train=%d val=%d test=%d zero-day=%d", len(train), len(val), len(test), len(zero_day))

    # 3) features
    enc = LabelEncoder().fit(train["Family"])
    y_train, y_val = enc.transform(train["Family"]), enc.transform(val["Family"])
    cols = feature_columns(train)
    features = select_features(train[cols], y_train, top_k=top_k)

    # 4) supervised classifier
    clf = train_classifier(train[features], y_train, n_estimators=n_estimators)
    log.info("classifier val macro-F1: %.4f",
             classifier_metrics(y_val, clf.predict(val[features]), list(enc.classes_))["macro_f1"])

    # 5) anomaly detector on benign traffic only
    ae = FlowAutoencoder().fit(train.loc[train["Family"] == config.BENIGN, features])
    thr = ae.calibrate(val.loc[val["Family"] == config.BENIGN, features])
    log.info("autoencoder threshold (p%.1f of benign val): %.5f", config.ANOMALY_PERCENTILE, thr)

    # 6) evaluation on the test set + zero-day set
    engine = AlertEngine(encoder=enc)
    y_test = enc.transform(test["Family"])
    proba = clf.predict_proba(test[features])
    metrics = {"classifier": classifier_metrics(y_test, proba.argmax(1), list(enc.classes_))}
    full = pd.concat([test, zero_day], ignore_index=True)
    alerts = engine.decide(clf.predict_proba(full[features]), ae.score(full[features]), thr)
    metrics["alerts"] = alert_metrics(full["Family"], alerts)
    metrics["zero_day_families"] = sorted(zero_day["Family"].unique().tolist())
    metrics["features"] = features
    metrics["rows"] = {"train": len(train), "val": len(val), "test": len(test), "zero_day": len(zero_day)}
    metrics["split"] = split
    metrics["train_seconds"] = round(time.time() - t0, 1)

    plot_confusion(y_test, proba.argmax(1), list(enc.classes_), config.REPORTS_DIR / "confusion_matrix.png")
    s = ae.score(full[features])
    plot_anomaly_hist(s, (full["Family"] == config.BENIGN).to_numpy(), thr, config.REPORTS_DIR / "anomaly_scores.png")

    bundle = {"classifier": clf, "encoder": enc, "features": features, "autoencoder": ae,
              "threshold": thr, "engine": engine, "version": "1.0.0"}
    joblib.dump(bundle, out_bundle)
    with open(config.REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    log.info("saved model bundle -> %s", out_bundle)
    c, a = metrics["classifier"], metrics["alerts"]
    log.info("TEST  macro-F1=%.4f  FPR=%.4f  | alert FPR=%.4f  alert detection=%.4f",
             c["macro_f1"], c.get("false_positive_rate") or 0, a["alert_false_positive_rate"] or 0,
             a["alert_detection_rate"] or 0)
    for fam in metrics["zero_day_families"]:
        log.info("zero-day %-14s detection rate %.3f", fam, a["per_family"].get(fam, {}).get("detection_rate", float("nan")))
    return metrics


def main() -> None:
    """Command-line entry point: parse arguments, configure logging and call :func:`run`."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.DATA_SAMPLE), help="folder with CIC-IDS2017 CSV files")
    ap.add_argument("--split", choices=["stratified", "day"], default="stratified")
    ap.add_argument("--test-days", nargs="*", default=["Friday"])
    ap.add_argument("--holdout", nargs="*", default=config.DEFAULT_HOLDOUT_FAMILIES,
                    help="families excluded from classifier training (zero-day simulation)")
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--nrows", type=int, default=None, help="read only N rows per file (quick experiments)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    np.random.seed(config.RANDOM_STATE)
    run(args.data, args.split, args.test_days, args.holdout, args.top_k, args.n_estimators, args.nrows)


if __name__ == "__main__":
    main()
