"""Unit + end-to-end tests. Run: pytest -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import clean, load_flows, normalise_label


def _raw_frame() -> pd.DataFrame:
    return pd.DataFrame({
        " Source IP": ["1.1.1.1", "2.2.2.2", "2.2.2.2", "3.3.3.3"],
        " Flow Duration": [10, 0, 0, 30],
        "Flow Bytes/s": [1.0, np.inf, np.inf, 3.0],
        " Fwd Header Length": [20, 40, 40, 60],
        " Fwd Header Length.1": [20, 40, 40, 60],
        " Constant": [1, 1, 1, 1],
        " Label": ["BENIGN", "DoS Hulk", "DoS Hulk", "Web Attack – XSS"],
    })


def test_normalise_label():
    assert normalise_label("DoS Hulk") == "DoS"
    assert normalise_label("Web Attack � Brute Force") == "Web Attack"
    assert normalise_label("SSH-Patator") == "Brute Force"
    assert normalise_label("PortScan") == "PortScan"


def test_clean_removes_leakage_inf_duplicates():
    df = _raw_frame()
    df.columns = df.columns.str.strip()
    out = clean(df)
    assert "Source IP" not in out.columns                 # identifier removed (leakage)
    assert "Fwd Header Length.1" not in out.columns       # duplicated column removed
    assert "Constant" not in out.columns                  # constant column removed
    assert np.isfinite(out.select_dtypes("number").to_numpy()).all()
    assert list(out["Family"]) == ["BENIGN", "Web Attack"]


def test_load_sample_has_days():
    df = load_flows(config.DATA_SAMPLE, nrows=50)
    assert set(df[config.DAY_COL]) >= {"Monday", "Friday"}
    assert "Label" in df.columns                           # leading spaces stripped


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from src.train import run
    bundle = tmp_path_factory.mktemp("m") / "bundle.joblib"
    metrics = run(str(config.DATA_SAMPLE), n_estimators=60, top_k=20, out_bundle=bundle)
    return bundle, metrics


def test_end_to_end_training(trained):
    _, m = trained
    assert m["classifier"]["macro_f1"] > 0.85
    assert m["classifier"]["false_positive_rate"] < 0.05
    assert set(m["zero_day_families"]) >= {"Bot", "Infiltration"}


def test_predict_and_api(trained):
    from src.predict import NIDSPredictor, aggregate_alerts
    bundle, _ = trained
    pred = NIDSPredictor(bundle)
    raw = pd.read_csv(config.DATA_SAMPLE / "Friday-WorkingHours-Afternoon.pcap_ISCX.csv", nrows=300)
    out = pred.predict(raw)
    assert len(out) == 300
    assert {"predicted_label", "confidence", "anomaly_score", "alert", "top_features"} <= set(out.columns)
    assert out["confidence"].between(0, 1).all()
    assert isinstance(aggregate_alerts(out), pd.DataFrame)
