"""Step 4: choose the imputer and inputs, tune the models, calibrate the winner.

Every choice below is made with cross-validation on the training split only. The
test split is scored once, at the end, in src.evaluate.

Run:  python -m src.train
"""
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
    cross_val_predict, cross_val_score,
)

from src import config, preprocess
from src.metrics import evaluate, threshold_for_sensitivity
from src.models import SIMPLICITY_ORDER, make_pipeline, search_spaces

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=config.SEED)
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)


def reference_models() -> dict:
    """Two untuned models (one linear, one tree-based) used for design decisions."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=config.SEED),
    }


def cv_auc(pipeline, X, y):
    scores = cross_val_score(pipeline, X, y, cv=CV, scoring="roc_auc", n_jobs=-1)
    return float(scores.mean()), float(scores.std())


def compare_imputers(X, y) -> str:
    rows = []
    for imputer in ["median", "knn", "iterative"]:
        for name, model in reference_models().items():
            mean, std = cv_auc(make_pipeline(model, imputer), X, y)
            rows.append({"imputer": imputer, "model": name, "cv_roc_auc": mean, "cv_std": std})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULT_DIR / "imputer_comparison.csv", index=False)
    means = table.groupby("imputer")["cv_roc_auc"].mean()
    best = means.idxmax()
    return best if means[best] - means["median"] > config.IMPUTER_AUC_TOLERANCE else "median"


def rank_features(X, y, imputer: str) -> None:
    filled = SimpleImputer(strategy="median").fit_transform(X)
    information = mutual_info_classif(filled, y, random_state=config.SEED)

    # Permutation importance measured on held-out folds, averaged over both reference models.
    drops = []
    for train_index, valid_index in FOLDS.split(X, y):
        for model in reference_models().values():
            fitted = make_pipeline(model, imputer).fit(X.iloc[train_index], y.iloc[train_index])
            result = permutation_importance(
                fitted, X.iloc[valid_index], y.iloc[valid_index], scoring="roc_auc",
                n_repeats=20, random_state=config.SEED, n_jobs=-1)
            drops.append(result.importances_mean)

    full = {n: cv_auc(make_pipeline(m, imputer), X, y)[0] for n, m in reference_models().items()}
    ablation = []
    for feature in X.columns:
        reduced = X.drop(columns=feature)
        change = [full[n] - cv_auc(make_pipeline(m, imputer), reduced, y)[0]
                  for n, m in reference_models().items()]
        ablation.append(float(np.mean(change)))

    pd.DataFrame({
        "feature": X.columns,
        "mutual_information": information,
        "permutation_importance": np.mean(drops, axis=0),
        "auc_lost_when_removed": ablation,
    }).sort_values("permutation_importance", ascending=False).to_csv(
        config.RESULT_DIR / "feature_ranking.csv", index=False)


def choose_features(X, y, imputer: str):
    """Apply the rule fixed in config: keep the friendly inputs if little is lost."""
    candidates = {
        "All 8 features": config.ALL_FEATURES,
        "Friendly 6 (no skin fold, no pedigree)": config.FRIENDLY_FEATURES,
        "Friendly 6 + pedigree": config.FRIENDLY_FEATURES + ["DiabetesPedigreeFunction"],
        "Shared with NHANES (5)": config.SHARED_FEATURES,
        "Glucose, BMI, Age": ["Glucose", "BMI", "Age"],
        "Glucose only": ["Glucose"],
    }
    rows = []
    for label, features in candidates.items():
        for name, model in reference_models().items():
            mean, std = cv_auc(make_pipeline(model, imputer), X[features], y)
            rows.append({"feature_set": label, "n_features": len(features), "model": name,
                         "cv_roc_auc": mean, "cv_std": std})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULT_DIR / "feature_set_comparison.csv", index=False)

    best = table.groupby("feature_set")["cv_roc_auc"].max()
    loss = float(best["All 8 features"] - best["Friendly 6 (no skin fold, no pedigree)"])
    if loss <= config.SUBSET_AUC_TOLERANCE:
        chosen = config.FRIENDLY_FEATURES
        reason = "friendly subset is within the tolerance of all 8 features"
    else:
        # Keep whichever extra feature actually matters, as an optional input.
        gain = float(best["Friendly 6 + pedigree"] - best["Friendly 6 (no skin fold, no pedigree)"])
        if best["All 8 features"] - best["Friendly 6 + pedigree"] <= config.SUBSET_AUC_TOLERANCE:
            chosen = config.FRIENDLY_FEATURES + ["DiabetesPedigreeFunction"]
            reason = f"pedigree score adds {gain:.4f} ROC-AUC and is kept as an optional input"
        else:
            chosen = config.ALL_FEATURES
            reason = "dropping inputs loses more than the tolerance"
    decision = {"chosen_features": chosen, "auc_loss_of_friendly_subset": loss,
                "tolerance": config.SUBSET_AUC_TOLERANCE, "reason": reason}
    return chosen, decision


def tune_models(X, y, imputer: str):
    rows, fitted = [], {}
    for name, (model, space, n_iter) in search_spaces().items():
        pipeline = make_pipeline(model, imputer)
        if space:
            search = RandomizedSearchCV(
                pipeline, space, n_iter=n_iter, scoring="roc_auc", cv=CV,
                random_state=config.SEED, n_jobs=-1, refit=True)
            search.fit(X, y)
            best_index = search.best_index_
            mean = float(search.cv_results_["mean_test_score"][best_index])
            std = float(search.cv_results_["std_test_score"][best_index])
            default_mean = cv_auc(pipeline, X, y)[0]
            fitted[name] = search.best_estimator_
            params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        else:
            mean, std = cv_auc(pipeline, X, y)
            default_mean = mean
            fitted[name] = pipeline.fit(X, y)
            params = {}
        params = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in params.items()}
        rows.append({"model": name, "default_cv_roc_auc": default_mean, "tuned_cv_roc_auc": mean,
                     "tuned_cv_std": std, "settings_tried": n_iter, "best_params": json.dumps(params)})
        print(f"{name:25s} default {default_mean:.4f}  tuned {mean:.4f} ± {std:.4f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULT_DIR / "tuning_results.csv", index=False)
    return table, fitted


def pick_winner(table: pd.DataFrame) -> dict:
    """Simplest model whose CV score is within one standard error of the best."""
    candidates = table[table["model"].isin(SIMPLICITY_ORDER)].set_index("model")
    top = candidates["tuned_cv_roc_auc"].idxmax()
    margin = candidates.loc[top, "tuned_cv_std"] / np.sqrt(FOLDS.get_n_splits())
    cutoff = candidates.loc[top, "tuned_cv_roc_auc"] - margin
    winner = next(n for n in SIMPLICITY_ORDER if candidates.loc[n, "tuned_cv_roc_auc"] >= cutoff)
    return {"highest_cv_model": top, "one_standard_error": float(margin),
            "cutoff": float(cutoff), "chosen_model": winner}


def calibrate(pipeline, X, y):
    """Compare raw, sigmoid and isotonic probabilities with cross-validation."""
    options = {"none": clone(pipeline)}
    for method in ["sigmoid", "isotonic"]:
        options[method] = CalibratedClassifierCV(clone(pipeline), method=method, cv=FOLDS)

    rows, predictions = [], {}
    for method, estimator in options.items():
        if method == "none" and not hasattr(estimator, "predict_proba"):
            continue
        probability = cross_val_predict(
            estimator, X, y, cv=FOLDS, method="predict_proba", n_jobs=-1)[:, 1]
        predictions[method] = probability
        rows.append({"method": method, "cv_brier": brier_score_loss(y, probability),
                     "cv_log_loss": log_loss(y, probability),
                     "cv_roc_auc": roc_auc_score(y, probability),
                     "mean_predicted": probability.mean(), "observed_rate": y.mean()})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULT_DIR / "calibration_comparison.csv", index=False)
    scores = table.set_index("method")["cv_brier"]
    best = scores.idxmin()
    # Sigmoid has fewer parameters; prefer it unless something is clearly better.
    if "sigmoid" in scores and scores["sigmoid"] - scores[best] < 0.001:
        best = "sigmoid"
    final = options[best].fit(X, y)
    return best, final, predictions[best]


def leakage_demo(X, y, imputer: str) -> None:
    """Show how a common mistake inflates scores (not used by the final model)."""
    model = reference_models()["Random Forest"]
    clean = cv_auc(make_pipeline(model, imputer), X, y)[0]

    # Mistake: fill gaps with the median of each CLASS, using every row, before splitting.
    leaked = X.copy()
    for column in leaked.columns:
        leaked[column] = leaked[column].fillna(leaked.groupby(y)[column].transform("median"))
    wrong = cv_auc(make_pipeline(model, imputer), leaked, y)[0]
    pd.DataFrame([
        {"practice": "Imputation inside the pipeline (correct)", "cv_roc_auc": clean},
        {"practice": "Class-wise median before splitting (leaky)", "cv_roc_auc": wrong},
    ]).to_csv(config.RESULT_DIR / "leakage_demo.csv", index=False)


def main() -> None:
    frame = preprocess.load_pima()
    X_train, X_test, y_train, y_test = preprocess.split_pima(frame)
    print(f"train {len(X_train)} rows, test {len(X_test)} rows (test kept aside)")

    imputer = compare_imputers(X_train, y_train)
    print("imputer:", imputer)
    rank_features(X_train, y_train, imputer)
    features, feature_decision = choose_features(X_train, y_train, imputer)
    print("features:", features, "|", feature_decision["reason"])
    leakage_demo(X_train, y_train, imputer)

    table, fitted = tune_models(X_train[features], y_train, imputer)
    choice = pick_winner(table)
    name = choice["chosen_model"]
    print("winner:", name, choice)

    method, final, out_of_fold = calibrate(fitted[name], X_train[features], y_train)
    threshold = threshold_for_sensitivity(y_train, out_of_fold, config.TARGET_SENSITIVITY)
    if threshold >= config.HIGH_RISK_CUT:
        raise RuntimeError("screening threshold is above the high-risk cut; review the bands")
    print(f"calibration: {method}; screening threshold: {threshold}")

    out = pd.DataFrame({"y": y_train.values, "probability": out_of_fold})
    out.to_csv(config.RESULT_DIR / "train_out_of_fold.csv", index=False)

    # Typical people used as the comparison point for explanations. Gaps are filled
    # with training medians so that "typical" always means a real number.
    filler = SimpleImputer(strategy="median").fit(X_train[features])
    background = pd.DataFrame(filler.transform(X_train[features]), columns=features)
    background = background.sample(100, random_state=config.SEED).reset_index(drop=True)

    metadata = {
        "features": features,
        "model_name": name,
        "imputer": imputer,
        "calibration": method,
        "screening_threshold": threshold,
        "high_risk_cut": config.HIGH_RISK_CUT,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "training_positive_rate": float(y_train.mean()),
        "out_of_fold_metrics": evaluate(y_train, out_of_fold, threshold),
        "training_ranges": {f: [float(X_train[f].min()), float(X_train[f].max())] for f in features},
        "training_medians": {f: float(X_train[f].median()) for f in features},
        "feature_decision": feature_decision,
        "model_choice": choice,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "seed": config.SEED,
    }
    joblib.dump({"model": final, "background": background, "metadata": metadata,
                 "tuned_models": fitted}, config.MODEL_DIR / "model.joblib", compress=3)
    (config.MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (config.RESULT_DIR / "decisions.json").write_text(json.dumps(
        {"imputer": imputer, "features": feature_decision, "model": choice,
         "calibration": method, "screening_threshold": threshold}, indent=2))
    print("saved", config.MODEL_DIR / "model.joblib")


if __name__ == "__main__":
    main()
