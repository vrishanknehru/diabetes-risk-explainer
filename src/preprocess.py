"""Step 2: clean the raw files.

Imputation and scaling are deliberately NOT done here. They live inside the model
pipeline so that they are learned from training folds only.

Run:  python -m src.preprocess
"""
import json

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

from src import config

PIMA_COLUMNS = {
    "preg": "Pregnancies", "plas": "Glucose", "pres": "BloodPressure",
    "skin": "SkinThickness", "insu": "Insulin", "mass": "BMI",
    "pedi": "DiabetesPedigreeFunction", "age": "Age", "class": config.TARGET,
}


def mark_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace impossible zeros with NaN."""
    cleaned = frame.copy()
    columns = [c for c in config.ZERO_IS_MISSING if c in cleaned.columns]
    cleaned[columns] = cleaned[columns].replace(0, np.nan)
    return cleaned


def load_pima() -> pd.DataFrame:
    records, _ = arff.loadarff(config.RAW_DIR / "pima_diabetes.arff")
    frame = pd.DataFrame(records).rename(columns=PIMA_COLUMNS)
    labels = frame[config.TARGET].str.decode("utf-8")
    frame[config.TARGET] = (labels == "tested_positive").astype(int)
    return mark_missing(frame[config.ALL_FEATURES + [config.TARGET]])


def split_pima(frame: pd.DataFrame):
    """Stratified 80/20 split. The test part is not used for any decision."""
    return train_test_split(
        frame[config.ALL_FEATURES], frame[config.TARGET],
        test_size=0.20, stratify=frame[config.TARGET], random_state=config.SEED,
    )


def build_nhanes_label(hba1c: pd.Series, told_diabetes: pd.Series) -> pd.Series:
    """1 if HbA1c >= 6.5% or a doctor has said so; NaN if neither can be judged.

    The 2-hour glucose value is intentionally not an argument: it is a model input.
    """
    positive = (hba1c >= 6.5) | (told_diabetes == 1)
    negative = (hba1c < 6.5) & (told_diabetes != 1)
    label = pd.Series(np.nan, index=hba1c.index)
    label[negative] = 0.0
    label[positive] = 1.0
    return label


def _read(name: str, suffix: str, columns: list) -> pd.DataFrame:
    frame = pd.read_sas(config.RAW_DIR / f"{name}_{suffix}.xpt")
    return frame.reindex(columns=["SEQN"] + columns)


def load_nhanes() -> pd.DataFrame:
    """One row per adult who has a 2-hour glucose result and a usable label."""
    cycles = []
    for year, suffix in config.NHANES_CYCLES:
        merged = _read("OGTT", suffix, ["LBXGLT"])
        for name, columns in [
            ("DEMO", ["RIAGENDR", "RIDAGEYR", "RIDEXPRG"]),
            ("BMX", ["BMXBMI", "BMXTRI"]),
            ("BPX", ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]),
            ("GHB", ["LBXGH"]),
            ("DIQ", ["DIQ010"]),
            ("RHQ", ["RHQ131", "RHQ160"]),
        ]:
            merged = merged.merge(_read(name, suffix, columns), on="SEQN", how="left")
        merged["Cycle"] = f"{year}-{int(year) + 1}"
        cycles.append(merged)
    raw = pd.concat(cycles, ignore_index=True)

    diastolic = raw[["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]].astype(float)
    # SAS transport files store zero as a tiny positive number, so use a threshold.
    diastolic = diastolic.where(diastolic > 1)

    pregnancies = raw["RHQ160"].where(raw["RHQ160"] < 30)   # 77 / 99 = refused / unknown
    pregnancies = pregnancies.mask(raw["RHQ131"] == 2, 0)   # never pregnant
    pregnancies = pregnancies.mask(raw["RIAGENDR"] == 1, 0)  # men
    pregnancies = pregnancies.where(pregnancies.isna(), pregnancies.round())

    frame = pd.DataFrame({
        "SEQN": raw["SEQN"].astype(int),
        "Cycle": raw["Cycle"],
        "Female": (raw["RIAGENDR"] == 2).astype(int),
        "PregnantNow": (raw["RIDEXPRG"] == 1).astype(int),
        "Pregnancies": pregnancies,
        "Glucose": raw["LBXGLT"],
        "BloodPressure": diastolic.mean(axis=1),
        "SkinThickness": raw["BMXTRI"],
        "BMI": raw["BMXBMI"],
        "Age": raw["RIDAGEYR"],
        config.TARGET: build_nhanes_label(raw["LBXGH"], raw["DIQ010"]),
    })
    keep = (
        frame["Glucose"].notna() & frame[config.TARGET].notna()
        & (frame["Age"] >= 21) & (frame["PregnantNow"] == 0)
    )
    frame = frame[keep].reset_index(drop=True)
    frame[config.TARGET] = frame[config.TARGET].astype(int)
    return mark_missing(frame)


def main() -> None:
    pima = load_pima()
    nhanes = load_nhanes()
    pima.to_csv(config.PROCESSED_DIR / "pima_clean.csv", index=False)
    nhanes.to_csv(config.PROCESSED_DIR / "nhanes_clean.csv", index=False)

    women = nhanes[nhanes["Female"] == 1]
    summary = {
        "pima": {
            "rows": len(pima),
            "positive": int(pima[config.TARGET].sum()),
            "positive_rate": round(float(pima[config.TARGET].mean()), 4),
            "duplicate_rows": int(pima.duplicated().sum()),
            "missing_count": {c: int(pima[c].isna().sum()) for c in config.ALL_FEATURES},
            "missing_percent": {
                c: round(float(pima[c].isna().mean() * 100), 1) for c in config.ALL_FEATURES
            },
        },
        "nhanes_all_adults": {
            "rows": len(nhanes),
            "positive": int(nhanes[config.TARGET].sum()),
            "positive_rate": round(float(nhanes[config.TARGET].mean()), 4),
            "missing_percent": {
                c: round(float(nhanes[c].isna().mean() * 100), 1) for c in config.SHARED_FEATURES
            },
        },
        "nhanes_women": {
            "rows": len(women),
            "positive": int(women[config.TARGET].sum()),
            "positive_rate": round(float(women[config.TARGET].mean()), 4),
        },
    }
    (config.RESULT_DIR / "cleaning_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
