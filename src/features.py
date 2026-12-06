"""Feature selection: correlation filter + Random-Forest importance."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from . import config

log = logging.getLogger(__name__)


def drop_correlated(X: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    """Remove one column of every highly correlated feature pair.

    Computes the absolute Pearson correlation matrix, walks its upper triangle
    and drops any column whose correlation with an earlier column exceeds
    ``threshold``. This reduces redundancy before importance ranking.

    Args:
        X: Numeric feature matrix.
        threshold: Absolute correlation above which a column is dropped.

    Returns:
        Names of the columns to KEEP, in their original order.
    """
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    keep = [c for c in X.columns if c not in to_drop]
    log.info("correlation filter: %d -> %d features", X.shape[1], len(keep))
    return keep


def rank_by_importance(X: pd.DataFrame, y: np.ndarray, top_k: int = 30) -> list[str]:
    """Rank features with a quick Random Forest and keep the top ``top_k``.

    A small balanced ``RandomForestClassifier`` is fitted on ``X``/``y`` and its
    ``feature_importances_`` are sorted in descending order.

    Args:
        X: Feature matrix (already correlation-filtered).
        y: Encoded class labels.
        top_k: Number of features to keep.

    Returns:
        The ``top_k`` most important column names, most important first.
    """
    rf = RandomForestClassifier(n_estimators=150, max_depth=14, n_jobs=-1, class_weight="balanced",
                                random_state=config.RANDOM_STATE)
    rf.fit(X, y)
    order = np.argsort(-rf.feature_importances_)
    keep = [X.columns[i] for i in order[:top_k]]
    log.info("importance ranking: kept top %d features", len(keep))
    return keep


def select_features(X: pd.DataFrame, y: np.ndarray, corr_threshold: float = 0.95, top_k: int = 30) -> list[str]:
    """Full feature-selection pipeline: correlation filter, then importance ranking.

    Args:
        X: Numeric feature matrix of the training split.
        y: Encoded class labels of the training split.
        corr_threshold: Passed to :func:`drop_correlated`.
        top_k: Maximum number of features to keep (capped at the number of
            columns that survive the correlation filter).

    Returns:
        Final list of feature names used by the classifier and autoencoder.
    """
    keep = drop_correlated(X, corr_threshold)
    return rank_by_importance(X[keep], y, top_k=min(top_k, len(keep)))
