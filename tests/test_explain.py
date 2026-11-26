"""The explanation must add up to the number shown to the user."""
import joblib
import numpy as np
import pytest

from src import config
from src.explain import Explainer

PEOPLE = {
    "all inputs": {"Pregnancies": 4, "Glucose": 165, "BloodPressure": 86,
                   "Insulin": 200, "BMI": 34.5, "Age": 48},
    "optional inputs blank": {"Pregnancies": None, "Glucose": 140, "BloodPressure": None,
                              "Insulin": None, "BMI": 28, "Age": 35},
}


@pytest.fixture(scope="module")
def explainer():
    return Explainer(joblib.load(config.MODEL_DIR / "model.joblib"))


@pytest.mark.parametrize("person", PEOPLE.values(), ids=PEOPLE.keys())
def test_contributions_add_up_to_the_prediction(explainer, person):
    result = explainer.explain(person)
    total = result["typical_risk"] + sum(result["contributions"].values())
    assert total == pytest.approx(result["risk"], abs=1e-6)
    assert 0 <= result["risk"] <= 1


def test_blank_inputs_are_never_listed_as_causes(explainer):
    result = explainer.explain(PEOPLE["optional inputs blank"])
    assert set(result["contributions"]) == {"Glucose", "BMI", "Age"}
    assert set(result["not_provided"]) == {"Pregnancies", "BloodPressure", "Insulin"}


def test_higher_glucose_gives_higher_risk(explainer):
    person = PEOPLE["all inputs"]
    risks = [explainer.explain(dict(person, Glucose=g))["risk"] for g in (80, 120, 160, 200)]
    assert np.all(np.diff(risks) > 0)


def test_nothing_entered_is_an_error(explainer):
    with pytest.raises(ValueError):
        explainer.explain({})
