"""Non-learned reference detector.

Classic watchdog rule: a node whose overheard forwarding ratio stays below a
threshold is malicious. Every ML model in the comparison has to beat this, and
its failure mode -- flagging congested honest nodes -- is the point of the
project.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class ThresholdDetector(BaseEstimator, ClassifierMixin):
    def __init__(self, drop_threshold: float = 0.5, grayhole_threshold: float = 0.2):
        self.drop_threshold = drop_threshold
        self.grayhole_threshold = grayhole_threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y) if y is not None else np.array([0, 1, 2])
        self.ratio_idx_ = getattr(self, "ratio_idx_", 0)
        return self

    def set_ratio_index(self, idx: int) -> "ThresholdDetector":
        """Index of obs_fwd_ratio in the feature matrix."""
        self.ratio_idx_ = idx
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        ratio = X[:, getattr(self, "ratio_idx_", 0)]
        drop = 1.0 - ratio
        out = np.zeros(len(X), dtype=int)
        if len(self.classes_) > 2:
            out[drop >= self.grayhole_threshold] = 2
            out[drop >= self.drop_threshold] = 1
        else:
            out[drop >= self.grayhole_threshold] = 1
        return out

    def predict_proba(self, X):
        pred = self.predict(X)
        proba = np.zeros((len(pred), len(self.classes_)))
        for i, c in enumerate(self.classes_):
            proba[pred == c, i] = 1.0
        return proba
