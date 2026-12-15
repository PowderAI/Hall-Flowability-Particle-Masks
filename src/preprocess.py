"""Fold-safe tabular preprocessing: optional log1p (decided on train skew), z-score, NaN indicator + train median."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skew


class FeaturePreprocessor:
    """fit() sees training rows only; transform() applies frozen train statistics to any split.

    log_candidates: base feature names (e.g. granulometric_r50_px) -> every column starting with that name
    and ending in a mean/raw suffix is log1p-transformed if |skew(train)| > threshold.
    nan_cols: columns that always get a missing indicator (imputed with the train median before scaling).
    """

    def __init__(self, columns, log_candidates=(), skew_threshold=1.0, nan_cols=()):
        self.columns = list(columns)
        self.log_candidates = list(log_candidates)
        self.skew_threshold = skew_threshold
        self.nan_cols = [c for c in nan_cols if c in self.columns]

    def _is_log_candidate(self, c):
        return any(c == b or c == f"{b}_mean" for b in self.log_candidates)

    def fit(self, df: pd.DataFrame):
        X = df[self.columns].astype(float)
        self.log_cols_ = []
        for c in self.columns:
            if self._is_log_candidate(c):
                v = X[c].dropna().to_numpy()
                if len(v) > 2 and np.all(v >= 0) and abs(skew(v)) > self.skew_threshold:
                    self.log_cols_.append(c)
        X = self._log(X)
        self.median_ = X.median()
        Xi = X.fillna(self.median_)
        self.mean_ = Xi.mean()
        self.std_ = Xi.std(ddof=0).replace(0, 1.0)
        self.n_fit_ = len(df)
        return self

    def _log(self, X):
        X = X.copy()
        for c in self.log_cols_:
            X[c] = np.log1p(X[c])
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._log(df[self.columns].astype(float))
        ind = [X[c].isna().astype(float).to_numpy()[:, None] for c in self.nan_cols]
        Z = ((X.fillna(self.median_) - self.mean_) / self.std_).to_numpy()
        out = np.hstack([Z] + ind) if ind else Z
        assert np.isfinite(out).all()
        return out.astype(np.float32)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    @property
    def out_names(self):
        return self.columns + [f"{c}_missing" for c in self.nan_cols]
