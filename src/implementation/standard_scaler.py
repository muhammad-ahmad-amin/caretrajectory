from typing import Optional

import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance feature scaler."""

    def __init__(self, copy: bool = True):
        self.copy = copy
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y=None) -> "StandardScaler":
        X_arr = np.asarray(X, dtype=np.float32)
        mean = np.mean(X_arr, axis=0, dtype=np.float64)
        var = np.mean((X_arr - mean.astype(np.float32)) ** 2, axis=0, dtype=np.float64)
        std = np.sqrt(var)
        std[std == 0.0] = 1.0
        self.mean_ = mean.astype(np.float32)
        self.scale_ = std.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Call fit() before transform().")
        X_arr = np.array(X, dtype=np.float32, copy=True) if self.copy else np.asarray(X)
        X_arr -= self.mean_
        X_arr /= self.scale_
        return X_arr

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)
