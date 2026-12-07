"""Training-only TF-IDF fitting, multinomial linear models and majority baseline."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import model_text


def vectorizer(config: dict) -> TfidfVectorizer:
    options = dict(config["vectorizer"])
    options["ngram_range"] = tuple(options["ngram_range"])
    return TfidfVectorizer(**options)


def classifier(config: dict, c: float) -> LogisticRegression:
    # For >=3 classes, sklearn 1.7 lbfgs minimizes multinomial softmax loss.
    return LogisticRegression(C=c, class_weight=config["class_weight"],
                              random_state=config["seed"], **config["logistic_regression"])


def fit_majority(labels: np.ndarray) -> dict[str, Any]:
    model = DummyClassifier(strategy="most_frequent")
    model.fit(np.zeros((len(labels), 1)), labels)
    return {"model": model, "vectorizer": None, "history": False}


def predict(bundle: dict, examples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    features = (bundle["vectorizer"].transform([model_text(e, bundle["history"]) for e in examples])
                if bundle["vectorizer"] is not None else np.zeros((len(examples), 1)))
    model = bundle["model"]
    assert list(model.classes_) == [-1, 0, 1]
    return model.predict(features), model.predict_proba(features)
