"""Input checks and the sentences shown to the user."""
import joblib
import pytest

from src import config, plain_english
from src.explain import Explainer

GOOD = {"Pregnancies": 1, "Glucose": 120, "BloodPressure": 72,
        "Insulin": None, "BMI": 27.5, "Age": 35}


@pytest.fixture(scope="module")
def explainer():
    return Explainer(joblib.load(config.MODEL_DIR / "model.joblib"))


def report_for(explainer, **changes):
    explanation = explainer.explain(dict(GOOD, **changes))
    return plain_english.build_report(explanation, explainer.metadata)


def test_good_inputs_pass():
    assert plain_english.validate(GOOD) == []


@pytest.mark.parametrize("name", plain_english.REQUIRED)
def test_required_inputs(name):
    errors = plain_english.validate(dict(GOOD, **{name: None}))
    assert errors == [f"{plain_english.FEATURES[name]['label']} is required."]


@pytest.mark.parametrize("name, value", [("Glucose", 0), ("BMI", 200), ("Age", 12),
                                         ("BloodPressure", 500), ("Insulin", -3)])
def test_impossible_values_are_rejected(name, value):
    errors = plain_english.validate(dict(GOOD, **{name: value}))
    assert len(errors) == 1 and "must be between" in errors[0]


def test_pregnancies_must_be_whole():
    assert plain_english.validate(dict(GOOD, Pregnancies=1.5))


@pytest.mark.parametrize("risk, band", [(0.0, "Low"), (0.29, "Moderate"),
                                        (0.59, "Moderate"), (0.60, "High")])
def test_risk_bands(risk, band):
    assert plain_english.risk_band(risk, threshold=0.29, high_cut=0.60) == band


@pytest.mark.parametrize("name, value, outside", [
    ("Glucose", 139, False), ("Glucose", 140, True), ("Glucose", 200, True),
    ("BMI", 18.4, True), ("BMI", 24.9, False), ("BMI", 25, True),
    ("BloodPressure", 79, False), ("BloodPressure", 80, True), ("Insulin", 900, False),
])
def test_reference_ranges(name, value, outside):
    assert plain_english.range_note(name, value)[1] is outside


def test_low_risk_text(explainer):
    report = report_for(explainer, Pregnancies=0, Glucose=90, BloodPressure=70,
                        BMI=22, Age=24)
    assert report["band"] == "Low"
    assert report["headline"].startswith("Low risk")
    assert report["actions"] == []
    assert report["urgent"] is None
    assert any("lowered your risk" in r["sentence"] for r in report["reasons"])


def test_high_risk_text(explainer):
    report = report_for(explainer, Pregnancies=4, Glucose=165, BloodPressure=86,
                        BMI=34.5, Age=48)
    assert report["band"] == "High"
    assert report["reasons"][0]["feature"] == "Glucose"
    assert "raised your risk" in report["reasons"][0]["sentence"]
    assert report["actions"]
    assert report["warnings"] == []


def test_reasons_are_sorted_by_size(explainer):
    sizes = [abs(r["points"]) for r in report_for(explainer)["reasons"]]
    assert sizes == sorted(sizes, reverse=True)


def test_missing_input_text(explainer):
    report = report_for(explainer, Insulin=None, Pregnancies=None)
    assert "number of pregnancies and 2-hour insulin blank" in report["skipped"]
    assert {r["feature"] for r in report["reasons"]}.isdisjoint({"Insulin", "Pregnancies"})


def test_nothing_skipped(explainer):
    assert report_for(explainer, Insulin=125)["skipped"] is None


def test_very_high_glucose_is_flagged(explainer):
    assert "see a doctor" in report_for(explainer, Glucose=250)["urgent"]


def test_values_outside_training_data_are_flagged(explainer):
    warnings = report_for(explainer, Age=90)["warnings"]
    assert len(warnings) == 1 and "outside what the model learned from" in warnings[0]
