"""Matched separate lexical channels and a shared-embedding linear control."""
from __future__ import annotations
import time
import warnings
import numpy as np
from scipy.sparse import hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .models import vectorizer
from .representations import COMPONENT_FIELDS


def fit_channels(examples: list[dict], config: dict) -> dict:
    mappings = {}
    for field in (*COMPONENT_FIELDS, "history_text"):
        mappings[field] = vectorizer(config).fit([e[field] for e in examples])
    return mappings


def channel_features(mappings: dict, examples: list[dict], history: bool):
    fields = (*COMPONENT_FIELDS, "history_text") if history else COMPONENT_FIELDS
    # Each channel already has unit L2 norm; do not renormalize their concatenation.
    return hstack([mappings[field].transform([e[field] for e in examples]) for field in fields], format="csr")


def fit_linear(features, labels: np.ndarray, c: float, seed: int = 467):
    model = LogisticRegression(C=c, class_weight="balanced", random_state=seed,
                               solver="lbfgs", max_iter=3000, tol=1e-4)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, labels)
    assert model.classes_.tolist() == [-1, 0, 1]
    return model


def linear_predict(bundle: dict, examples: list[dict], u: np.ndarray | None) -> np.ndarray:
    if bundle["family"] in {"L0", "L1"}:
        features = channel_features(bundle["mappings"], examples, bundle["family"] == "L1")
    else:
        features = bundle["scaler"].transform(u)
    with threadpool_limits(limits=1):
        return bundle["model"].predict_proba(features)
