"""Streamlit dashboard for the AI Network Intrusion Detection System.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.predict import NIDSPredictor, aggregate_alerts  # noqa: E402

st.set_page_config(page_title="AI NIDS", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def load_predictor() -> NIDSPredictor:
    if not config.BUNDLE_PATH.exists():
        from src.train import run
        with st.spinner("No trained model found - training on the bundled sample data (≈10 s)…"):
            run(str(config.DATA_SAMPLE))
    return NIDSPredictor(config.BUNDLE_PATH)


def load_metrics() -> dict | None:
    p = config.REPORTS_DIR / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


pred = load_predictor()
st.title("🛡️ AI-Powered Network Intrusion Detection")
st.caption("XGBoost attack classifier + autoencoder anomaly detector · CIC-IDS2017 flow features")

tab_score, tab_model, tab_flow = st.tabs(["Score traffic", "Model performance", "Explain a flow"])

with tab_score:
    st.subheader("Upload flows (CIC-IDS2017 / CICFlowMeter CSV)")
    samples = sorted(p.name for p in config.DATA_SAMPLE.glob("*.csv"))
    col1, col2 = st.columns([2, 1])
    up = col1.file_uploader("CSV file", type=["csv"])
    choice = col2.selectbox("…or use a sample day", ["(none)"] + samples, index=len(samples))
    df = None
    if up is not None:
        df = pd.read_csv(up, low_memory=False)
    elif choice != "(none)":
        df = pd.read_csv(config.DATA_SAMPLE / choice, low_memory=False)

    if df is not None:
        with st.spinner(f"Scoring {len(df):,} flows…"):
            res = pred.predict(df)
        st.session_state["last_df"], st.session_state["last_res"] = df, res
        a = res[res["alert"]]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Flows scored", f"{len(res):,}")
        m2.metric("Alerts", f"{len(a):,}")
        m3.metric("Alert rate", f"{len(a) / max(len(res), 1):.1%}")
        m4.metric("Unknown anomalies", f"{(a['alert_type'] == 'Unknown anomaly').sum():,}")
        c1, c2 = st.columns(2)
        c1.markdown("**Alerts by type**")
        c1.bar_chart(a["alert_type"].value_counts())
        c2.markdown("**Alerts by severity**")
        c2.bar_chart(a["severity"].value_counts())
        st.markdown("**Aggregated incidents** (one per source IP / type / 5-min window)")
        st.dataframe(aggregate_alerts(res).head(200))
        with st.expander("All flow-level alerts"):
            st.dataframe(a.head(2000))
        st.download_button("Download predictions CSV", res.to_csv(index=False), "predictions.csv", "text/csv")

with tab_model:
    m = load_metrics()
    if not m:
        st.info("Train the model to see metrics: `python -m src.train`")
    else:
        c, a = m["classifier"], m["alerts"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Macro-F1 (test)", f"{c['macro_f1']:.3f}")
        k2.metric("Flow FPR", f"{(c.get('false_positive_rate') or 0):.2%}")
        k3.metric("Alert FPR", f"{(a['alert_false_positive_rate'] or 0):.2%}")
        k4.metric("Alert detection rate", f"{(a['alert_detection_rate'] or 0):.2%}")
        rep = pd.DataFrame(c["report"]).T.drop(index=["accuracy"], errors="ignore")
        st.markdown("**Per-class report**")
        st.dataframe(rep.style.format("{:.3f}"))
        st.markdown("**Detection per family (incl. zero-day families never seen by the classifier)**")
        st.dataframe(pd.DataFrame(a["per_family"]).T)
        for img in ("confusion_matrix.png", "anomaly_scores.png"):
            p = config.REPORTS_DIR / img
            if p.exists():
                st.image(str(p), caption=img)

with tab_flow:
    res, df = st.session_state.get("last_res"), st.session_state.get("last_df")
    if res is None:
        st.info("Score some traffic in the first tab, then pick a flow here.")
    else:
        only_alerts = st.checkbox("Show alerts only", value=True)
        idx_pool = res.index[res["alert"]] if only_alerts and res["alert"].any() else res.index
        i = st.selectbox("Flow index", idx_pool[:500])
        row = res.loc[i]
        st.write(f"**Prediction:** {row['predicted_label']} · confidence {row['confidence']:.3f} · "
                 f"anomaly score {row['anomaly_score']:.4f} (threshold {pred.threshold:.4f})")
        st.write(f"**Alert:** {row['alert_type'] or 'none'} {('· severity ' + row['severity']) if row['severity'] else ''}")
        st.write("**Why (top SHAP contributions):**", row.get("top_features", ""))
        flow = df.rename(columns=lambda c: str(c).strip()).iloc[i][pred.features]
        st.dataframe(flow.rename("value").to_frame())
