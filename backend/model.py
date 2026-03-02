from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelBundle:
    scaler: StandardScaler
    clf: SGDClassifier
    classes_: np.ndarray
    n_updates: int = 0
    n_samples_seen: int = 0


def new_model() -> ModelBundle:
    scaler = StandardScaler(with_mean=True, with_std=True)

    clf = SGDClassifier(
        loss="log_loss",
        alpha=0.0001,
        max_iter=1,          # one pass per update
        learning_rate="optimal",
        tol=None,
        random_state=42,
    )

    classes = np.array([0, 1], dtype="int64")
    return ModelBundle(scaler=scaler, clf=clf, classes_=classes)


def partial_update(bundle: ModelBundle, X: np.ndarray, y: np.ndarray) -> ModelBundle:
    if X.size == 0 or y.size == 0:
        return bundle

    # update scaler incrementally
    bundle.scaler.partial_fit(X)
    Xs = bundle.scaler.transform(X)

    # update classifier incrementally
    if not hasattr(bundle.clf, "classes_"):
        bundle.clf.partial_fit(Xs, y, classes=bundle.classes_)
    else:
        bundle.clf.partial_fit(Xs, y)

    bundle.n_updates += 1
    bundle.n_samples_seen += int(len(y))
    return bundle


def predict_proba_1(bundle: ModelBundle, X: np.ndarray) -> np.ndarray:
    Xs = bundle.scaler.transform(X)
    proba = bundle.clf.predict_proba(Xs)
    return proba[:, 1]