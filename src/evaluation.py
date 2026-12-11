import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

LABELS = ["H", "D", "A"]


def _proba_hda(model, X):
    proba = model.predict_proba(X)
    order = [list(model.classes_).index(c) for c in LABELS]
    return proba[:, order]


def evaluate(model, X, y):
    """Main classification metrics, macro and per class, plus log loss."""
    y = np.asarray(y)
    pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, labels=LABELS, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, labels=LABELS, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
        "log_loss": log_loss(y, model.predict_proba(X), labels=list(model.classes_)),
    }
    f1_per_class = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
    recall_per_class = recall_score(y, pred, labels=LABELS, average=None, zero_division=0)
    for label, f1, rec in zip(LABELS, f1_per_class, recall_per_class):
        metrics[f"f1_{label}"] = f1
        metrics[f"recall_{label}"] = rec
    return metrics


def compare_models(models, X, y):
    """One row of metrics per fitted model, sorted by log loss."""
    rows = {name: evaluate(model, X, y) for name, model in models.items()}
    return pd.DataFrame(rows).T.sort_values("log_loss")


def per_class_report(model, X, y):
    report = classification_report(y, model.predict(X), labels=LABELS, output_dict=True, zero_division=0)
    return pd.DataFrame(report).T.loc[LABELS]


def plot_confusion(model, X, y, title=None, ax=None, normalize="true"):
    """Confusion matrix with rows normalised by true class (H, D, A order)."""
    cm = confusion_matrix(y, model.predict(X), labels=LABELS, normalize=normalize)
    disp = ConfusionMatrixDisplay(cm, display_labels=LABELS)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format=".2f" if normalize else "d")
    disp.ax_.grid(False)
    disp.ax_.set_xlabel("Prédit")
    disp.ax_.set_ylabel("Réel")
    if title:
        disp.ax_.set_title(title)
    return disp.ax_


def permutation_importances(model, X, y, n_repeats=5, seed=42, scoring="neg_log_loss"):
    """Permutation importance on the raw input columns of the pipeline."""
    result = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=seed,
                                    scoring=scoring, n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns, "importance": result.importances_mean,
                          "std": result.importances_std})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True))


def plot_importances(importances, top=15, ax=None):
    data = importances.head(top).iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.4 * len(data) + 1))
    ax.barh(data["feature"], data["importance"], xerr=data["std"], color="#3b6ea5")
    ax.set_xlabel("Hausse de la log loss quand la variable est mélangée")
    return ax


def prediction_examples(model, X, meta):
    """Predicted probabilities next to the real outcome for a few matches."""
    proba = _proba_hda(model, X)
    out = meta[["date", "home_team", "away_team", "tournament", "home_score", "away_score", "result"]].copy()
    out["p_H"], out["p_D"], out["p_A"] = proba[:, 0], proba[:, 1], proba[:, 2]
    out["prediction"] = model.predict(X)
    out["correct"] = out["prediction"] == out["result"]
    return out
