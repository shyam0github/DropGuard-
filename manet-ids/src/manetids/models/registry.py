"""Model zoo. Every entry returns an unfitted sklearn-compatible estimator so
the training loop stays identical across models."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .baseline import ThresholdDetector

MODEL_NAMES = [
    "threshold_baseline",
    "decision_tree",
    "random_forest",
    "xgboost",
    "mlp",
    "svm_rbf",
]

NEEDS_SCALING = {"mlp", "svm_rbf"}


def build_model(name: str, seed: int = 42, class_weight: str | None = "balanced"):
    if name == "threshold_baseline":
        return ThresholdDetector()

    if name == "decision_tree":
        est = DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, class_weight=class_weight, random_state=seed
        )
    elif name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=5,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=seed,
        )
    elif name == "xgboost":
        from xgboost import XGBClassifier

        est = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=seed,
        )
    elif name == "mlp":
        est = MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=600, early_stopping=True, random_state=seed
        )
    elif name == "svm_rbf":
        est = SVC(kernel="rbf", C=4.0, gamma="scale", class_weight=class_weight, probability=True,
                  random_state=seed)
    else:
        raise ValueError(f"unknown model: {name}")

    if name in NEEDS_SCALING:
        return Pipeline([("scale", StandardScaler()), ("clf", est)])
    return est
