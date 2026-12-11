"""Cleaning -> features -> training -> evaluation -> saved model, in one command.

    python scripts/run_pipeline.py            # full run
    python scripts/run_pipeline.py --n-iter 5 # faster search
"""
import argparse
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import compare_models, evaluate  # noqa: E402
from src.features import FEATURE_COLUMNS, build_features, chronological_split  # noqa: E402
from src.models import SEED, baselines, candidate_models, make_pipeline, save_model, tune_model  # noqa: E402
from src.preprocessing import PROCESSED_DIR, clean_results, load_raw, save_processed  # noqa: E402

REPORTS_DIR = ROOT / "reports"
START = time.time()


def log(msg):
    print(f"[{time.time() - START:6.1f}s] {msg}", flush=True)


def main(n_iter, n_splits):
    random.seed(SEED)
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=UserWarning)

    raw = load_raw()
    played, upcoming, report = clean_results(raw["results"], raw["former_names"])
    save_processed(played, upcoming)
    log(f"nettoyage : {report['played_rows']} matchs joués, {report['upcoming_rows']} à venir")

    features = build_features(played)
    features.to_csv(PROCESSED_DIR / "features.csv", index=False)
    train, valid, test = chronological_split(features)
    log(f"features : train {len(train)}, validation {len(valid)}, test {len(test)}")

    fitted, tuned, best_params = {}, {}, {}
    for name, model in baselines().items():
        fitted[name] = model.fit(train, train["result"])
    for name, estimator in candidate_models().items():
        fitted[name] = make_pipeline(estimator).fit(train[FEATURE_COLUMNS], train["result"])
        search = tune_model(name, train, train["result"], n_iter=n_iter, n_splits=n_splits)
        tuned[name] = search.best_estimator_
        best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        log(f"{name} : CV log loss {-search.best_score_:.4f}")

    before = compare_models(fitted, valid, valid["result"])
    after = compare_models({f"{k} (optimisé)": v for k, v in tuned.items()}, valid, valid["result"])
    validation_table = pd.concat([before, after]).sort_values("log_loss")
    print(validation_table.round(4).to_string())

    # for each algorithm keep the default or tuned version, whichever is better on validation
    final_models = {}
    for name in tuned:
        use_tuned = after.loc[f"{name} (optimisé)", "log_loss"] <= before.loc[name, "log_loss"]
        final_models[name] = tuned[name] if use_tuned else fitted[name]
        if not use_tuned:
            best_params[name] = {}
    best_name = min(final_models, key=lambda k: validation_table.loc[[k, f"{k} (optimisé)"], "log_loss"].min())
    log(f"meilleur modèle sur la validation : {best_name}")

    train_valid = pd.concat([train, valid])
    test_models = {name: model.fit(train_valid, train_valid["result"]) for name, model in baselines().items()}
    for name, model in final_models.items():
        test_models[name] = model.fit(train_valid[FEATURE_COLUMNS], train_valid["result"])
    final = test_models[best_name]
    test_table = compare_models(test_models, test, test["result"])
    print(test_table.round(4).to_string())

    REPORTS_DIR.mkdir(exist_ok=True)
    validation_table.to_csv(REPORTS_DIR / "validation_comparison.csv")
    test_table.to_csv(REPORTS_DIR / "test_comparison.csv")

    test_metrics = evaluate(final, test, test["result"])
    metadata = {
        "model": best_name,
        "params": best_params[best_name],
        "seed": SEED,
        "train_period": [str(train["date"].min().date()), str(valid["date"].max().date())],
        "test_period": [str(test["date"].min().date()), str(test["date"].max().date())],
        "n_train": len(train_valid),
        "n_test": len(test),
        "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
        "history_end": str(played["date"].max().date()),
    }
    path = save_model(final, metadata)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str))
    log(f"modèle sauvegardé dans {path.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=20, help="combinaisons testées par modèle")
    parser.add_argument("--n-splits", type=int, default=5, help="plis du TimeSeriesSplit")
    args = parser.parse_args()
    main(args.n_iter, args.n_splits)
