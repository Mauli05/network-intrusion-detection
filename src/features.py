"""Feature selection: correlation filter + Random-Forest importance."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from . import config

log = logging.getLogger(__name__)


def drop_correlated(X: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    """Return the columns to KEEP after removing one of each highly correlated pair."""
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    keep = [c for c in X.columns if c not in to_drop]
    log.info("correlation filter: %d -> %d features", X.shape[1], len(keep))
    return keep


def rank_by_importance(X: pd.DataFrame, y: np.ndarray, top_k: int = 30) -> list[str]:
    """Quick Random Forest to rank features; keep the top_k."""
    rf = RandomForestClassifier(n_estimators=150, max_depth=14, n_jobs=-1, class_weight="balanced",
                                random_state=config.RANDOM_STATE)
    rf.fit(X, y)
    order = np.argsort(-rf.feature_importances_)
    keep = [X.columns[i] for i in order[:top_k]]
    log.info("importance ranking: kept top %d features", len(keep))
    return keep


def select_features(X: pd.DataFrame, y: np.ndarray, corr_threshold: float = 0.95, top_k: int = 30) -> list[str]:
    keep = drop_correlated(X, corr_threshold)
    return rank_by_importance(X[keep], y, top_k=min(top_k, len(keep)))
