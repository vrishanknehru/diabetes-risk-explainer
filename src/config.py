"""Shared paths, constants and feature definitions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RESULT_DIR = ROOT / "reports" / "results"

for _d in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, FIG_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "Outcome"

ALL_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
# Numbers an ordinary person can get from a routine check-up or lab report.
FRIENDLY_FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "Insulin", "BMI", "Age"]
# Measured the same way in both Pima and NHANES (NHANES insulin is fasting, not 2-hour).
SHARED_FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"]

# In Pima a zero in these columns is physically impossible and means "not recorded".
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Decisions fixed before looking at any results.
SUBSET_AUC_TOLERANCE = 0.01   # keep the friendly subset if it loses at most this much CV ROC-AUC
IMPUTER_AUC_TOLERANCE = 0.005  # prefer median imputation unless another beats it by more
TARGET_SENSITIVITY = 0.80      # screening threshold: catch at least this share of cases
HIGH_RISK_CUT = 0.60           # start of the "high" band

NHANES_CYCLES = [
    ("2005", "D"), ("2007", "E"), ("2009", "F"),
    ("2011", "G"), ("2013", "H"), ("2015", "I"),
]
NHANES_FILES = ["DEMO", "BMX", "BPX", "OGTT", "GHB", "DIQ", "RHQ"]
