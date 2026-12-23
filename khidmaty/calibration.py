"""
Temperature scaling: one parameter, fitted on out-of-fold predictions, so the
confidence the backend sees means something.

Without it the raw softmax sits around 0.99 on text the model has never seen,
and the 0.55/0.80 review thresholds are meaningless. The earlier review measured
exactly this: out-of-scope complaints answered at 98 to 99%.
"""
from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
from scipy.optimize import minimize_scalar


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray, classes: List[str]) -> float:
    """Pick the T that minimises negative log-likelihood on out-of-fold probs."""
    index = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([index[v] for v in y_true])
    logits = np.log(np.clip(probs, 1e-9, 1.0))

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = _softmax(logits / t)
        return float(-np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)).mean())

    result = minimize_scalar(nll, bounds=(-2.0, 3.0), method="bounded")
    return float(np.exp(result.x))


class CalibratedPipeline:
    """A fitted pipeline plus a temperature. Predictions are unchanged; only the
    probabilities are rescaled."""

    def __init__(self, pipeline: Any, temperature: float = 1.0):
        self.pipeline = pipeline
        self.temperature = float(temperature)
        self.classes_: List[str] = list(getattr(pipeline, "classes_", []))

    def fit(self, X, y=None):
        self.pipeline.fit(X, y)
        self.classes_ = list(self.pipeline.classes_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        probs = self.pipeline.predict_proba(X)
        logits = np.log(np.clip(probs, 1e-9, 1.0))
        return _softmax(logits / max(self.temperature, 1e-3))

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.array([self.classes_[i] for i in probs.argmax(axis=1)])

    def get_params(self, deep: bool = True) -> dict:
        return {"pipeline": self.pipeline, "temperature": self.temperature}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
