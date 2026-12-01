"""Loading and cleaning of CIC-IDS2017-format flow CSV files."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

DAY_RE = re.compile(r"^(Monday|Tuesday|Wednesday|Thursday|Friday)", re.I)


def load_flows(path: str | Path, files: Iterable[str] | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load one CSV or every CSV in a folder. Adds a `Day` column derived from the file name."""
    path = Path(path)
    csvs = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if files:
        csvs = [c for c in csvs if c.name in set(files)]
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {path}")
    frames = []
    for f in csvs:
        df = pd.read_csv(f, low_memory=False, nrows=nrows, encoding_errors="replace")
        m = DAY_RE.match(f.name)
        df[config.DAY_COL] = m.group(1).capitalize() if m else f.stem
        frames.append(df)
        log.info("loaded %-58s %8d rows", f.name, len(df))
    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.str.strip()          # real CSVs have leading spaces in column names
    return df


def normalise_label(label: str) -> str:
    """Map raw labels (e.g. 'DoS Hulk', 'Web Attack – XSS') to attack families."""
    label = str(label).strip()
    if re.match(config.WEB_ATTACK_PATTERN, label):
        return "Web Attack"
    return config.FAMILY_MAP.get(label, label)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the well-known data-quality problems of CIC-IDS2017.

    * inf values (division by zero in rate features) -> NaN -> dropped
    * exact duplicate rows -> dropped
    * identifier columns (IPs, ports, timestamps) -> dropped (data leakage)
    * duplicated / constant columns -> dropped
    """
    n0 = len(df)
    df = df.drop(columns=[c for c in config.ID_COLS if c in df.columns])
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=num_cols).drop_duplicates().reset_index(drop=True)

    # duplicated columns such as "Fwd Header Length.1"
    feat = df[num_cols]
    dup = feat.T.duplicated()
    df = df.drop(columns=list(feat.columns[dup.to_numpy()]))
    # constant columns carry no information
    const = [c for c in df.select_dtypes(include="number").columns if df[c].nunique() <= 1]
    df = df.drop(columns=const)

    df["Family"] = df[config.LABEL_COL].map(normalise_label)
    log.info("clean: %d -> %d rows, dropped %d duplicate + %d constant columns",
             n0, len(df), int(dup.sum()), len(const))
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All numeric columns except labels/metadata."""
    return [c for c in df.select_dtypes(include="number").columns if c not in {config.LABEL_COL, "Family"}]
