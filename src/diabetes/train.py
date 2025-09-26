from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

try:
    from .data import load_diabetes_data
    from .models import build_model_pipelines
except ImportError:  # running as a script without package context
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_root = os.path.abspath(os.path.join(current_dir, os.pardir))
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from diabetes.data import load_diabetes_data  # type: ignore
    from diabetes.models import build_model_pipelines  # type: ignore


@dataclass
class TrainConfig:
    data_path: str | None
    out_dir: str
    cv_folds: int
    test_size: float
    random_state: int


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train diabetes classifiers and select best model")
    parser.add_argument("--data", type=str, default=None, help="Path to diabetes CSV (optional)")
    parser.add_argument("--out", type=str, default="artifacts", help="Output directory for artifacts")
    parser.add_argument("--cv", type=int, default=5, help="CV folds")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    return TrainConfig(args.data, args.out, args.cv, args.test_size, args.seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_confusion(cm: np.ndarray, classes: list[str], out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks, classes)
    ax.set_yticks(tick_marks, classes)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(cfg: TrainConfig) -> None:
    ensure_dir(cfg.out_dir)

    X, y = load_diabetes_data(cfg.data_path)
    numeric_features = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )

    models = build_model_pipelines(numeric_features)

    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)

    results_rows: list[dict] = []
    best_name: str | None = None
    best_estimator = None
    best_score = -np.inf

    for name, (pipe, grid) in models.items():
        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        search.fit(X_train, y_train)

        mean_cv = float(search.best_score_)
        results_rows.append({
            "model": name,
            "best_params": json.dumps(search.best_params_),
            "mean_cv_accuracy": mean_cv,
        })

        if mean_cv > best_score:
            best_score = mean_cv
            best_name = name
            best_estimator = search.best_estimator_

    assert best_estimator is not None and best_name is not None

    y_pred = best_estimator.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Save artifacts
    joblib.dump(best_estimator, os.path.join(cfg.out_dir, "best_model.joblib"))
    pd.DataFrame(results_rows).to_csv(os.path.join(cfg.out_dir, "cv_results.csv"), index=False)
    with open(os.path.join(cfg.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_name,
            "best_cv_accuracy": best_score,
            "test_accuracy": acc,
            "classification_report": report,
        }, f, indent=2)

    plot_confusion(cm, classes=["Non-diabetic", "Diabetic"], out_path=os.path.join(cfg.out_dir, "confusion_matrix.png"))

    print(f"Best model: {best_name} | CV acc={best_score:.3f} | Test acc={acc:.3f}")


if __name__ == "__main__":
    main(parse_args())

