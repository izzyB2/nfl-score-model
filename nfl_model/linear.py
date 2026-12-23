"""Small ridge regression on standardized predictors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray        # points per 1 SD of each feature
    intercept: float

    @classmethod
    def fit(cls, X, y, lam: float) -> "Ridge":
        X, y = np.asarray(X, float), np.asarray(y, float)
        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale = np.where(scale < 1e-9, 1.0, scale)
        Z = np.column_stack([np.ones(len(X)), (X - mean) / scale])
        penalty = np.diag([0.0] + [lam] * X.shape[1])   # intercept is not shrunk
        beta = np.linalg.solve(Z.T @ Z + penalty, Z.T @ y)
        return cls(mean, scale, beta[1:], float(beta[0]))

    def predict(self, X) -> np.ndarray:
        return self.intercept + ((np.asarray(X, float) - self.mean) / self.scale) @ self.coef
