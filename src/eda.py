"""Step 3: exploratory data analysis (figures and summary tables).

Run:  python -m src.eda
"""
import numpy as np
import pandas as pd
import seaborn as sns

from src import config, preprocess
from src.plotting import BLUE, GREY, ORANGE, plt, save

UNITS = {
    "Pregnancies": "count", "Glucose": "mg/dL (2-hour OGTT)", "BloodPressure": "mm Hg (diastolic)",
    "SkinThickness": "mm", "Insulin": "mu U/mL (2-hour)", "BMI": "kg/m²",
    "DiabetesPedigreeFunction": "score", "Age": "years",
}


def bin_edges(column: str, low: float, high: float, count: int) -> np.ndarray:
    """Equal-width bins. Whole-number counts get one bar per value, so no false gaps appear."""
    if column == "Pregnancies":
        return np.arange(np.floor(low), np.ceil(high) + 2) - 0.5
    return np.linspace(low, high, count + 1)


def main() -> None:
    pima = preprocess.load_pima()
    nhanes = preprocess.load_nhanes()
    features = config.ALL_FEATURES

    pima[features].describe().T.round(2).to_csv(config.RESULT_DIR / "pima_describe.csv")
    pima.groupby(config.TARGET)[features].median().T.round(2).to_csv(
        config.RESULT_DIR / "pima_median_by_outcome.csv")

    counts = pima[config.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    bars = ax.bar(["No diabetes", "Diabetes"], counts.values, color=[BLUE, ORANGE])
    ax.bar_label(bars)
    ax.set_title("Class balance (Pima)")
    ax.set_ylabel("People")
    save(fig, "eda_class_balance")

    missing = (pima[features].isna().mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = ax.barh(missing.index, missing.values, color=BLUE)
    ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.set_xlim(0, missing.max() * 1.18)
    ax.set_title("Missing values after treating impossible zeros as missing")
    ax.set_xlabel("% of rows")
    save(fig, "eda_missing")

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
    for ax, column in zip(axes.flat, features):
        bins = bin_edges(column, pima[column].min(), pima[column].max(), 20)
        for value, colour, name in [(0, BLUE, "No diabetes"), (1, ORANGE, "Diabetes")]:
            ax.hist(pima.loc[pima[config.TARGET] == value, column].dropna(), bins=bins,
                    alpha=0.6, color=colour, label=name)
        ax.set_title(column, fontsize=10)
        ax.set_xlabel(UNITS[column], fontsize=8)
    axes[0, 0].legend()
    save(fig, "eda_distributions")

    corr = pima[features + [config.TARGET]].corr(method="spearman")
    corr.round(3).to_csv(config.RESULT_DIR / "pima_correlation.csv")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.7}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Spearman correlation (Pima)")
    save(fig, "eda_correlation")

    women = nhanes[nhanes["Female"] == 1]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5))
    for ax, column in zip(axes.flat, config.SHARED_FEATURES):
        low = min(pima[column].min(), women[column].quantile(0.005))
        high = max(pima[column].max(), women[column].quantile(0.995))
        bins = bin_edges(column, low, high, 21)
        ax.hist(pima[column].dropna(), bins=bins, density=True, alpha=0.6, color=ORANGE, label="Pima")
        ax.hist(women[column].dropna(), bins=bins, density=True, alpha=0.6, color=GREY,
                label="NHANES women")
        ax.set_title(column, fontsize=10)
        ax.set_yticks([])
    unused = axes.flat[len(config.SHARED_FEATURES)]  # five inputs in six panels: legend goes here
    unused.axis("off")
    unused.legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    save(fig, "eda_pima_vs_nhanes")

    comparison = pd.DataFrame({
        "pima_median": pima[config.SHARED_FEATURES].median(),
        "nhanes_women_median": women[config.SHARED_FEATURES].median(),
    }).round(2)
    comparison.to_csv(config.RESULT_DIR / "pima_vs_nhanes_median.csv")
    print(comparison)
    print("figures written to", config.FIG_DIR)


if __name__ == "__main__":
    main()
