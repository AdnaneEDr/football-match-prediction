import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .features import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CLASSES = ["A", "D", "H"]


def build_preprocessor():
    """Imputation + scaling for numeric columns, one-hot encoding for the competition type."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("bool", "passthrough", BOOLEAN_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def make_pipeline(estimator):
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


def candidate_models(seed=SEED):
    """The four classifiers compared in the project, with sensible default settings."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=1, random_state=seed),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=seed),
    }


SEARCH_SPACES = {
    "Logistic Regression": {
        "model__alpha": loguniform(0.1, 1000),
        "model__class_weight": [None, "balanced"],
    },
    "Decision Tree": {
        "model__max_depth": randint(3, 15),
        "model__min_samples_leaf": randint(10, 300),
        "model__criterion": ["gini", "entropy"],
        "model__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "model__n_estimators": randint(150, 400),
        "model__max_depth": [6, 8, 10, 12, 16, None],
        "model__min_samples_leaf": randint(5, 80),
        "model__max_features": ["sqrt", 0.3, 0.5],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "Gradient Boosting": {
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_iter": randint(100, 500),
        "model__max_leaf_nodes": randint(8, 48),
        "model__min_samples_leaf": randint(20, 200),
        "model__l2_regularization": uniform(0, 2),
        "model__class_weight": [None, "balanced"],
    },
}


def tune_model(name, X, y, n_iter=20, n_splits=5, scoring="neg_log_loss", seed=SEED):
    """Randomized search with TimeSeriesSplit; X must be sorted by date."""
    search = RandomizedSearchCV(
        make_pipeline(candidate_models(seed)[name]),
        SEARCH_SPACES[name],
        n_iter=n_iter,
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring=scoring,
        n_jobs=-1,
        random_state=seed,
        refit=True,
    )
    search.fit(X[FEATURE_COLUMNS], y)
    return search


class EloBaseline(BaseEstimator, ClassifierMixin):
    """Naive baseline: the Elo expectation split between H and A, the draw rate taken from train."""

    def fit(self, X, y):
        self.classes_ = np.array(CLASSES)
        self.draw_rate_ = float(np.mean(np.asarray(y) == "D"))
        return self

    def predict_proba(self, X):
        e = np.asarray(X["elo_expected_home"], dtype=float)
        d = self.draw_rate_
        return np.column_stack([(1 - e) * (1 - d), np.full_like(e, d), e * (1 - d)])

    def predict(self, X):
        e = np.asarray(X["elo_expected_home"], dtype=float)
        return np.where(e >= 0.5, "H", "A")


def baselines():
    """Always predict a home win (with train class frequencies as probabilities) and the Elo rule."""
    return {
        "Baseline : toujours H": DummyClassifier(strategy="prior"),
        "Baseline : Elo": EloBaseline(),
    }


def save_model(pipeline, metadata, name="best_model", models_dir=MODELS_DIR):
    """Save the fitted pipeline with joblib next to a JSON metadata file."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "features": FEATURE_COLUMNS,
        "classes": [str(c) for c in pipeline.classes_],
        **metadata,
    }
    joblib.dump(pipeline, models_dir / f"{name}.joblib", compress=3)
    (models_dir / f"{name}_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default))
    return models_dir / f"{name}.joblib"


def load_model(name="best_model", models_dir=MODELS_DIR):
    """Return (pipeline, metadata) for a saved model."""
    models_dir = Path(models_dir)
    pipeline = joblib.load(models_dir / f"{name}.joblib")
    meta = json.loads((models_dir / f"{name}_metadata.json").read_text())
    return pipeline, meta


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    raise TypeError(type(obj))
