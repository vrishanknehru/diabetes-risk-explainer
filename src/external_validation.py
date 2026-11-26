"""Step 6: test the approach on NHANES, data the model has never seen.

A second model with the same algorithm and settings is trained on Pima using only
the inputs both datasets measure the same way, then applied to NHANES unchanged.

Run:  python -m src.external_validation
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config, preprocess
from src.metrics import bootstrap_ci, evaluate, threshold_for_sensitivity
from src.plotting import BLUE, GREY, INK, ORANGE, plt, save


def main() -> None:
    bundle = joblib.load(config.MODEL_DIR / "model.joblib")
    meta = bundle["metadata"]
    features = config.SHARED_FEATURES
    X_train, X_test, y_train, y_test = preprocess.split_pima(preprocess.load_pima())
    X_train, X_test = X_train[features], X_test[features]

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    base = clone(bundle["tuned_models"][meta["model_name"]])
    method = meta["calibration"]
    model = base if method == "none" else CalibratedClassifierCV(base, method=method, cv=folds)
    out_of_fold = cross_val_predict(
        model, X_train, y_train, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]
    threshold = threshold_for_sensitivity(y_train, out_of_fold, config.TARGET_SENSITIVITY)
    model.fit(X_train, y_train)

    nhanes = preprocess.load_nhanes()
    groups = {
        "Pima held-out test": (X_test, y_test.values),
        "NHANES women 21+": (nhanes.loc[nhanes["Female"] == 1, features],
                             nhanes.loc[nhanes["Female"] == 1, config.TARGET].values),
        "NHANES all adults 21+": (nhanes[features], nhanes[config.TARGET].values),
    }
    rows, predictions = [], {}
    for label, (X, y) in groups.items():
        probability = model.predict_proba(X)[:, 1]
        predictions[label] = (y, probability)
        result = evaluate(y, probability, threshold)
        interval = bootstrap_ci(y, probability, threshold, rounds=500)
        rows.append({"group": label, "people": len(y), "observed_rate": float(np.mean(y)),
                     "mean_predicted": float(probability.mean()), **result,
                     "roc_auc_low": interval["roc_auc"][0], "roc_auc_high": interval["roc_auc"][1]})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULT_DIR / "external_validation.csv", index=False)

    # How much of the ranking comes from glucose alone?
    glucose_only = pd.DataFrame(
        [{"group": label, "glucose_only_roc_auc": roc_auc_score(y, X["Glucose"].fillna(
            X_train["Glucose"].median()))} for label, (X, y) in groups.items()])
    glucose_only.to_csv(config.RESULT_DIR / "external_glucose_only.csv", index=False)
    (config.RESULT_DIR / "external_settings.json").write_text(json.dumps(
        {"features": features, "screening_threshold": threshold,
         "model": meta["model_name"], "calibration": method}, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (label, (y, p)), colour in zip(predictions.items(), [BLUE, ORANGE, GREY]):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=colour, label=f"{label} (AUC {roc_auc_score(y, p):.3f})")
        observed, predicted = calibration_curve(
            y, p, n_bins=5 if len(y) < 500 else 10, strategy="quantile")
        axes[1].plot(predicted, observed, "o-", color=colour, label=label)
    for ax in axes:
        ax.plot([0, 1], [0, 1], "--", color=INK, lw=0.8)
        ax.legend(fontsize=8)
    axes[0].set(title="Ranking ability travels", xlabel="False positive rate",
                ylabel="True positive rate")
    axes[1].set(title="Calibration on each group", xlabel="Predicted risk",
                ylabel="Share with diabetes", xlim=(0, 1), ylim=(0, 1))
    save(fig, "results_external_validation")
    print(table.round(3).to_string(index=False))
    print(glucose_only.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
