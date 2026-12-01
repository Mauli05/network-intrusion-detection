"""Central configuration: paths, column names and modelling constants."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SAMPLE = ROOT / "data" / "sample"
DATA_RAW = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BUNDLE_PATH = MODELS_DIR / "nids_bundle.joblib"

RANDOM_STATE = 42
LABEL_COL = "Label"
DAY_COL = "Day"
BENIGN = "BENIGN"

# Identifier columns leak the answer (attacker IP = attack) -> never use as features.
ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp"]

# Map raw CIC-IDS2017 labels to attack families (rare sub-classes are merged).
FAMILY_MAP = {
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "FTP-Patator": "Brute Force", "SSH-Patator": "Brute Force",
    "Heartbleed": "Other",
}
WEB_ATTACK_PATTERN = r"^Web Attack.*"

# Families removed from classifier training to simulate "zero-day" attacks
# that only the anomaly detector can catch.
DEFAULT_HOLDOUT_FAMILIES = ["Infiltration", "Bot"]

# Classes with fewer samples than this are not used to train the classifier.
MIN_CLASS_SAMPLES = 30

# Alert engine
CLASSIFIER_ALERT_CONFIDENCE = 0.90
ANOMALY_PERCENTILE = 99.5
