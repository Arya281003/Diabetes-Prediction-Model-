from __future__ import annotations

from typing import Dict, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def build_model_pipelines(numeric_features: list[str]) -> Dict[str, Tuple[Pipeline, dict]]:
    """
    Build pipelines and hyperparameter grids for model selection.

    Returns a dict: name -> (pipeline, param_grid)
    """

    # Numeric preprocessing: impute (safety) + scale where needed
    numeric_pre = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    scaler = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    pre_no_scale = ColumnTransformer(
        transformers=[("num", numeric_pre, numeric_features)]
    )

    pre_scale = ColumnTransformer(
        transformers=[("num", scaler, numeric_features)]
    )

    models: Dict[str, Tuple[Pipeline, dict]] = {}

    # Logistic Regression
    lr_pipe = Pipeline([
        ("pre", pre_scale),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_grid = {
        "clf__C": [0.1, 0.5, 1.0, 2.0, 5.0],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs"],
    }
    models["logreg"] = (lr_pipe, lr_grid)

    # Decision Tree
    dt_pipe = Pipeline([
        ("pre", pre_no_scale),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_grid = {
        "clf__max_depth": [None, 3, 5, 8, 12],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    }
    models["tree"] = (dt_pipe, dt_grid)

    # Random Forest
    rf_pipe = Pipeline([
        ("pre", pre_no_scale),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])
    rf_grid = {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_depth": [None, 5, 10, 15],
        "clf__min_samples_leaf": [1, 2, 4],
    }
    models["rf"] = (rf_pipe, rf_grid)

    # SVM (RBF)
    svm_pipe = Pipeline([
        ("pre", pre_scale),
        ("clf", SVC(kernel="rbf", probability=True)),
    ])
    svm_grid = {
        "clf__C": [0.5, 1.0, 2.0, 5.0],
        "clf__gamma": ["scale", 0.1, 0.01, 0.001],
    }
    models["svm"] = (svm_pipe, svm_grid)

    return models

