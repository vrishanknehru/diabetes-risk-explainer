"""Step 5: score the held-out test set once and draw the result figures.

Run:  python -m src.evaluate
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn import metrics as skm
from sklearn.calibration import calibration_curve

from src import config, preprocess
from src.explain import Explainer
from src.metrics import bootstrap_ci, evaluate
from src.plotting import BLUE, GREY, INK, ORANGE, plt, save


def scores_of(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compare_models(tuned: dict, X_test, y_test) -> pd.DataFrame:
    """Every tuned model at its default decision rule (probability 0.5 or SVM margin 0)."""
    rows = []
    for name, model in tuned.items():
        predicted = model.predict(X_test)
        score = scores_of(model, X_test)
        tn, fp, fn, tp = skm.confusion_matrix(y_test, predicted).ravel()
        rows.append({
            "model": name,
            "accuracy": skm.accuracy_score(y_test, predicted),
            "precision": skm.precision_score(y_test, predicted, zero_division=0),
            "recall": skm.recall_score(y_test, predicted),
            "specificity": tn / (tn + fp),
            "f1": skm.f1_score(y_test, predicted, zero_division=0),
            "roc_auc": skm.roc_auc_score(y_test, score),
            "pr_auc": skm.average_precision_score(y_test, score),
        })
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULT_DIR / "test_model_comparison.csv", index=False)
    return table


def plot_comparison(test_table: pd.DataFrame) -> None:
    tuning = pd.read_csv(config.RESULT_DIR / "tuning_results.csv")
    merged = tuning.merge(test_table, on="model")
    merged = merged[merged["model"] != "Dummy (majority class)"].sort_values("tuned_cv_roc_auc")
    position = np.arange(len(merged))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(position + 0.2, merged["tuned_cv_roc_auc"], 0.4, xerr=merged["tuned_cv_std"],
            color=BLUE, label="Cross-validation (train)", error_kw={"ecolor": GREY})
    ax.barh(position - 0.2, merged["roc_auc"], 0.4, color=ORANGE, label="Held-out test")
    ax.set_yticks(position, merged["model"])
    ax.set_xlim(0.5, 0.92)
    ax.set_xlabel("ROC-AUC (axis starts at 0.5 = random guessing)")
    ax.set_title("Model comparison")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, "results_model_comparison")


def plot_curves(tuned: dict, X_test, y_test, probability, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for model_name, model in tuned.items():
        if model_name.startswith("Dummy") or model_name == name:
            continue
        score = scores_of(model, X_test)
        fpr, tpr, _ = skm.roc_curve(y_test, score)
        precision, recall, _ = skm.precision_recall_curve(y_test, score)
        axes[0].plot(fpr, tpr, color=GREY, alpha=0.4, lw=1)
        axes[1].plot(recall, precision, color=GREY, alpha=0.4, lw=1)
    fpr, tpr, _ = skm.roc_curve(y_test, probability)
    precision, recall, _ = skm.precision_recall_curve(y_test, probability)
    axes[0].plot(fpr, tpr, color=BLUE, lw=2.2,
                 label=f"{name} (AUC {skm.roc_auc_score(y_test, probability):.3f})")
    axes[1].plot(recall, precision, color=BLUE, lw=2.2,
                 label=f"{name} (AP {skm.average_precision_score(y_test, probability):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color=INK, lw=0.8)
    axes[1].axhline(np.mean(y_test), ls="--", color=INK, lw=0.8)
    axes[0].set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall curve (test)", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.plot([], [], color=GREY, label="Other tuned models")
        ax.legend(fontsize=8)
    save(fig, "results_roc_pr")


def plot_calibration(y_train, out_of_fold, y_test, probability) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for y, p, colour, label, bins in [
        (y_train, out_of_fold, BLUE, "Training (out-of-fold)", 8),
        (y_test, probability, ORANGE, "Held-out test", 5),
    ]:
        observed, predicted = calibration_curve(y, p, n_bins=bins, strategy="quantile")
        ax.plot(predicted, observed, "o-", color=colour, label=label)
    ax.plot([0, 1], [0, 1], "--", color=INK, lw=0.8, label="Perfect")
    ax.set(title="Calibration", xlabel="Predicted risk", ylabel="Share who had diabetes",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    save(fig, "results_calibration")


def plot_confusion(result: dict, threshold: float) -> None:
    matrix = np.array([[result["tn"], result["fp"]], [result["fn"], result["tp"]]])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, value, ha="center", va="center", fontsize=15,
                color="white" if value > matrix.max() / 2 else INK)
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["No diabetes", "Diabetes"])
    ax.set_title(f"Test confusion matrix (flag at {threshold:.0%})")
    save(fig, "results_confusion_matrix")


def band_table(y, probability, threshold: float, high: float, split: str) -> list:
    rows = []
    for label, low_edge, high_edge in [
        ("Low", 0.0, threshold), ("Moderate", threshold, high), ("High", high, 1.01)
    ]:
        inside = (probability >= low_edge) & (probability < high_edge)
        rows.append({"split": split, "band": label, "people": int(inside.sum()),
                     "with_diabetes": int(y[inside].sum()),
                     "observed_rate": float(y[inside].mean()) if inside.any() else np.nan})
    return rows


def global_explanation(bundle: dict, X_test) -> None:
    explainer = Explainer(bundle)
    features = explainer.features
    # Gaps are filled with training medians for this summary picture only.
    filled = X_test[features].fillna(bundle["metadata"]["training_medians"])
    masker = shap.maskers.Independent(bundle["background"].to_numpy(float), max_samples=100)
    exact = shap.explainers.Exact(
        lambda v: explainer.predict(pd.DataFrame(v, columns=features)), masker)
    values = exact(filled.to_numpy(float), silent=True)
    importance = pd.DataFrame({
        "feature": features,
        "mean_abs_contribution_points": np.abs(values.values).mean(axis=0) * 100,
    }).sort_values("mean_abs_contribution_points", ascending=False)
    importance.to_csv(config.RESULT_DIR / "shap_global_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ordered = importance.iloc[::-1]
    bars = ax.barh(ordered["feature"], ordered["mean_abs_contribution_points"], color=BLUE)
    ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set_xlim(0, ordered["mean_abs_contribution_points"].max() * 1.15)
    ax.set_title("What drives the model overall (SHAP)")
    ax.set_xlabel("Average change in predicted risk (percentage points)")
    save(fig, "results_shap_importance")

    plt.figure()
    np.random.seed(config.SEED)  # the plot spreads dots randomly; seed it so the figure repeats
    shap.summary_plot(values.values * 100, filled, feature_names=features, show=False,
                      plot_size=(7.5, 4.2))
    plt.xlabel("Effect on predicted risk (percentage points)")
    save(plt.gcf(), "results_shap_summary")


def main() -> None:
    bundle = joblib.load(config.MODEL_DIR / "model.joblib")
    meta = bundle["metadata"]
    features, threshold = meta["features"], meta["screening_threshold"]
    X_train, X_test, y_train, y_test = preprocess.split_pima(preprocess.load_pima())
    X_train, X_test = X_train[features], X_test[features]

    test_table = compare_models(bundle["tuned_models"], X_test, y_test)
    probability = bundle["model"].predict_proba(X_test)[:, 1]
    final = {
        "model": meta["model_name"],
        "at_screening_threshold": evaluate(y_test, probability, threshold),
        "at_0.5": evaluate(y_test, probability, 0.5),
        "ci95_at_screening_threshold": bootstrap_ci(y_test, probability, threshold),
        "screening_threshold": threshold,
    }
    (config.RESULT_DIR / "final_test_metrics.json").write_text(json.dumps(final, indent=2))

    coefficients = np.mean(
        [c.estimator.named_steps["model"].coef_[0]
         for c in getattr(bundle["model"], "calibrated_classifiers_", [])
         if hasattr(c.estimator.named_steps["model"], "coef_")] or [[np.nan] * len(features)],
        axis=0)
    pd.DataFrame({"feature": features, "standardised_coefficient": coefficients}).to_csv(
        config.RESULT_DIR / "model_coefficients.csv", index=False)

    oof = pd.read_csv(config.RESULT_DIR / "train_out_of_fold.csv")
    bands = (band_table(oof["y"].values, oof["probability"].values, threshold,
                        meta["high_risk_cut"], "train (out-of-fold)")
             + band_table(y_test.values, probability, threshold, meta["high_risk_cut"], "test"))
    pd.DataFrame(bands).to_csv(config.RESULT_DIR / "risk_bands.csv", index=False)

    plot_comparison(test_table)
    plot_curves(bundle["tuned_models"], X_test, y_test, probability, meta["model_name"])
    plot_calibration(oof["y"], oof["probability"], y_test, probability)
    plot_confusion(final["at_screening_threshold"], threshold)
    global_explanation(bundle, X_test)

    print(test_table.round(3).to_string(index=False))
    print(json.dumps(final, indent=2))
    print(pd.DataFrame(bands).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
