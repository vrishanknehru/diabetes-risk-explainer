"""Step 8: turn numbers and SHAP contributions into sentences a non-medical reader can follow.

Reference ranges used (see the report for full citations):
  * 2-hour glucose tolerance test: American Diabetes Association, Standards of Care
    (140-199 mg/dL prediabetes, 200 mg/dL or more diabetes range).
  * BMI: World Health Organization adult cut-offs (18.5, 25, 30).
  * Diastolic blood pressure: 2017 ACC/AHA guideline (80 and 90 mm Hg).
No range is given for 2-hour insulin because there is no agreed one.
"""
import pandas as pd

FEATURES = {
    "Glucose": {"label": "2-hour glucose", "unit": "mg/dL", "changeable": True,
                "limits": (40, 600)},
    "BMI": {"label": "BMI", "unit": "kg/m²", "changeable": True, "limits": (10, 80)},
    "Age": {"label": "Age", "unit": "years", "changeable": False, "limits": (18, 100)},
    "Pregnancies": {"label": "Number of pregnancies", "unit": "", "changeable": False,
                    "limits": (0, 20)},
    "BloodPressure": {"label": "Blood pressure (lower number)", "unit": "mm Hg",
                      "changeable": True, "limits": (30, 180)},
    "Insulin": {"label": "2-hour insulin", "unit": "µU/mL", "changeable": False,
                "limits": (1, 1000)},
}
REQUIRED = ["Glucose", "BMI", "Age"]
SMALL_EFFECT_POINTS = 1.0

BAND_MEANING = {
    "Low": "Your numbers look more like those of people in the study who did not develop "
           "diabetes. Low does not mean zero.",
    "Moderate": "Your numbers are in a middle zone. It is worth getting a proper blood sugar "
                "test and talking it through with a doctor.",
    "High": "Your numbers look like those of people in the study who often had diabetes. "
            "Please see a doctor for a proper test.",
}


def _missing(value) -> bool:
    return value is None or pd.isna(value)


def validate(person: dict) -> list:
    """Return a list of problems; an empty list means the inputs can be used."""
    errors = []
    for name in REQUIRED:
        if _missing(person.get(name)):
            errors.append(f"{FEATURES[name]['label']} is required.")
    for name, info in FEATURES.items():
        value = person.get(name)
        if _missing(value):
            continue
        low, high = info["limits"]
        if not low <= value <= high:
            errors.append(f"{info['label']} must be between {low} and {high}.")
    pregnancies = person.get("Pregnancies")
    if not _missing(pregnancies) and pregnancies != int(pregnancies):
        errors.append("Number of pregnancies must be a whole number.")
    return errors


def risk_band(risk: float, threshold: float, high_cut: float) -> str:
    if risk >= high_cut:
        return "High"
    return "Moderate" if risk >= threshold else "Low"


def range_note(name: str, value: float):
    """(sentence, outside_healthy_range) or (None, False) when no agreed range exists."""
    if name == "Glucose":
        if value >= 200:
            return "200 or more is in the diabetes range.", True
        if value >= 140:
            return "140 to 199 is called the prediabetes range.", True
        return "It is below 140, where the prediabetes range starts.", False
    if name == "BMI":
        if value >= 30:
            return "30 or more is in the obesity range.", True
        if value >= 25:
            return "25 to 29.9 is in the overweight range.", True
        if value >= 18.5:
            return "18.5 to 24.9 is the healthy weight range.", False
        return "Below 18.5 is in the underweight range.", True
    if name == "BloodPressure":
        if value >= 90:
            return "A lower number of 90 or more is in the stage 2 high blood pressure range.", True
        if value >= 80:
            return "A lower number of 80 to 89 is in the stage 1 high blood pressure range.", True
        return "A lower number under 80 is below the high blood pressure range.", False
    return None, False


def format_value(name: str, value: float) -> str:
    number = f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{number} {FEATURES[name]['unit']}".strip()


def reason_sentence(name: str, value: float, points: float, typical: float) -> str:
    label = FEATURES[name]["label"]
    start = f"{label}: {format_value(name, value)}."
    compare = f"compared with a typical value in the study data ({format_value(name, typical)})"
    if abs(points) < SMALL_EFFECT_POINTS:
        return f"{start} This made almost no difference to your result (under 1 point)."
    direction = "raised" if points > 0 else "lowered"
    size = round(abs(points))
    unit = "point" if size == 1 else "points"
    return f"{start} This {direction} your risk by about {size} {unit}, {compare}."


def _action(name: str, value: float):
    outside = range_note(name, value)[1]
    if not outside:
        return None
    if name == "Glucose":
        return ("Blood sugar: ask a doctor about a repeat test, such as fasting glucose or "
                "HbA1c. One reading is not a diagnosis.")
    if name == "BMI":
        if value < 18.5:
            return "Body weight: yours is below the healthy range. Mention it to a doctor."
        return ("Body weight: this can change over time. A doctor or dietitian can suggest a "
                "goal and a plan that suit you.")
    if name == "BloodPressure":
        return ("Blood pressure: have it measured again, including the top number. One "
                "reading can be misleading.")
    return None


def build_report(explanation: dict, metadata: dict) -> dict:
    values = explanation["values"]
    typical = metadata["training_medians"]
    risk = explanation["risk"]
    band = risk_band(risk, metadata["screening_threshold"], metadata["high_risk_cut"])

    reasons = []
    for name, share in sorted(explanation["contributions"].items(), key=lambda kv: -abs(kv[1])):
        points = share * 100
        reasons.append({
            "feature": name, "label": FEATURES[name]["label"], "points": points,
            "sentence": reason_sentence(name, values[name], points, typical[name]),
            "range_note": range_note(name, values[name])[0],
            "changeable": FEATURES[name]["changeable"],
        })

    actions = [text for text in (_action(r["feature"], values[r["feature"]]) for r in reasons)
               if text]
    warnings = []
    for name, value in values.items():
        low, high = metadata["training_ranges"][name]
        if not low <= value <= high:
            warnings.append(
                f"{FEATURES[name]['label']} of {format_value(name, value)} is outside what the "
                f"model learned from ({low:g} to {high:g}), so treat this result with extra care.")
    blank = [FEATURES[name]["label"].lower() for name in explanation["not_provided"]]
    skipped = None
    if blank:
        listed = blank[0] if len(blank) == 1 else f"{', '.join(blank[:-1])} and {blank[-1]}"
        them = "it is not counted" if len(blank) == 1 else "they are not counted"
        estimate = "a typical value" if len(blank) == 1 else "typical values"
        skipped = (f"You left {listed} blank. The model filled in {estimate} as an estimate, "
                   f"and {them} among your reasons.")
    urgent = None
    if not _missing(values.get("Glucose")) and values["Glucose"] >= 200:
        urgent = ("A 2-hour glucose of 200 mg/dL or more is already in the diabetes range. "
                  "Please see a doctor soon, whatever the percentage below says.")
    return {
        "risk": risk, "percent": round(risk * 100), "band": band,
        "typical_percent": round(explanation["typical_risk"] * 100),
        "headline": f"{band} risk: about {round(risk * 100)} in 100",
        "meaning": BAND_MEANING[band], "reasons": reasons, "actions": actions,
        "warnings": warnings, "skipped": skipped, "urgent": urgent,
    }
