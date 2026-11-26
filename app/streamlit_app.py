"""Diabetes risk explainer.

Run from the project root:  streamlit run app/streamlit_app.py --server.address localhost
The app does not save what you type. It is held in the server's memory for your session only.
"""
import math
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, plain_english  # noqa: E402
from src.explain import Explainer  # noqa: E402
from src.plotting import BLUE, INK, ORANGE, plt  # noqa: E402

st.set_page_config(page_title="Diabetes Risk Explainer", page_icon="🩺", layout="centered")

BAND_BOX = {"Low": st.success, "Moderate": st.warning, "High": st.error}

HELP = {
    "Glucose": "Blood sugar measured 2 hours after drinking a standard 75 g sugar drink "
               "(oral glucose tolerance test). This is NOT fasting sugar and NOT HbA1c.",
    "BMI": "Weight in kilograms divided by height in metres squared.",
    "Age": "Your age in completed years.",
    "Pregnancies": "How many times you have been pregnant. Leave blank if you are not sure.",
    "BloodPressure": "The lower (diastolic) number of a blood pressure reading, "
                     "for example 72 in 118/72.",
    "Insulin": "Serum insulin measured 2 hours into the same glucose tolerance test. "
               "Most people do not have this. Leave it blank.",
}


@st.cache_resource
def load_explainer() -> Explainer:
    return Explainer(joblib.load(config.MODEL_DIR / "model.joblib"))


@st.cache_data(show_spinner=False, scope="session", max_entries=20)
def explain(person_items: tuple) -> dict:
    return load_explainer().explain(dict(person_items))


def number(name: str, label: str, step: float, whole: bool = False, placeholder: str = ""):
    return st.number_input(
        label, value=None, step=int(step) if whole else step,
        format="%d" if whole else "%.1f", help=HELP[name], placeholder=placeholder, key=name)


def input_form():
    st.subheader("Your numbers")
    with st.form("inputs"):
        left, right = st.columns(2)
        with left:
            glucose = number("Glucose", "2-hour glucose (mg/dL) *", 1.0, placeholder="e.g. 120")
            age = number("Age", "Age (years) *", 1, True, "e.g. 35")
            pressure = number("BloodPressure", "Blood pressure, lower number (mm Hg)", 1.0,
                              placeholder="optional")
        with right:
            bmi = number("BMI", "BMI (kg/m²) *", 0.1, placeholder="e.g. 27.5")
            pregnancies = number("Pregnancies", "Number of pregnancies", 1, True, "optional")
            insulin = number("Insulin", "2-hour insulin (µU/mL)", 1.0, placeholder="optional")
        st.caption("\\* required. Blank optional boxes are fine.")
        submitted = st.form_submit_button("Check my risk", type="primary")
    person = {"Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": pressure,
              "Insulin": insulin, "BMI": bmi, "Age": age}
    return submitted, person


def bmi_helper() -> None:
    with st.expander("I don't know my BMI"):
        left, right = st.columns(2)
        height = left.number_input("Height (cm)", 100.0, 230.0, value=None, step=1.0)
        weight = right.number_input("Weight (kg)", 25.0, 250.0, value=None, step=0.5)
        if height and weight:
            st.info(f"Your BMI is **{weight / (height / 100) ** 2:.1f}**. "
                    "Type it into the BMI box above.")


def contribution_chart(report: dict):
    reasons = report["reasons"][::-1]
    points = [r["points"] for r in reasons]
    figure, ax = plt.subplots(figsize=(7, 0.55 * len(reasons) + 1.1))
    bars = ax.barh([r["label"] for r in reasons], points,
                   color=[ORANGE if p > 0 else BLUE for p in points])
    ax.bar_label(bars, labels=[f"{p:+.0f}" if abs(p) >= 1 else "≈0" for p in points], padding=3)
    reach = max(max(abs(p) for p in points), 5) * 1.3
    ax.set_xlim(-reach, reach)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("← lowered your risk     points     raised your risk →")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    figure.tight_layout()
    return figure


def show_report(report: dict) -> None:
    st.divider()
    if report["urgent"]:
        st.error(f"**{report['urgent']}**", icon="⚠️")
    BAND_BOX[report["band"]](f"### {report['headline']}\n{report['meaning']}")
    st.progress(min(max(report["risk"], 0.0), 1.0))
    st.caption(
        "This percentage describes the study group the model learned from, where diabetes was "
        "unusually common. In the general population the real chance is usually much lower.")
    for text in report["warnings"]:
        st.warning(text)

    st.subheader("Why this result?")
    st.write(f"A typical starting point in the study data is about "
             f"**{report['typical_percent']} in 100**. Your numbers move it from there to "
             f"**{report['percent']} in 100**.")
    figure = contribution_chart(report)
    st.pyplot(figure)
    plt.close(figure)
    for reason in report["reasons"]:
        note = f" _{reason['range_note']}_" if reason["range_note"] else ""
        st.markdown(f"- {reason['sentence']}{note}")
    if report["skipped"]:
        st.info(report["skipped"])

    st.subheader("What you can look at")
    if report["actions"]:
        for text in report["actions"]:
            st.markdown(f"- {text}")
    else:
        st.write("None of the numbers you can change is outside its usual healthy range. "
                 "Keep up regular health check-ups.")
    fixed = [r["label"].lower() for r in report["reasons"]
             if not r["changeable"] and r["feature"] != "Insulin"
             and r["points"] >= plain_english.SMALL_EFFECT_POINTS]
    if fixed:
        st.caption(f"Part of the result comes from things that cannot be changed: "
                   f"{', '.join(fixed)}.")


def what_if(person: dict, report: dict) -> None:
    st.subheader("Try a what-if")
    options = {name: plain_english.FEATURES[name]["label"]
               for name in ("Glucose", "BMI", "BloodPressure") if person.get(name) is not None}
    name = st.selectbox("Number to change", list(options), format_func=options.get)
    low, high = load_explainer().metadata["training_ranges"][name]
    current = round(float(person[name]), 1)
    step = 0.1 if name == "BMI" else 1.0
    # The slider only stops on whole steps from its lower end, so count both ends
    # outwards from the person's own value.
    low = round(current - math.ceil(round((current - min(low, current)) / step, 6)) * step, 1)
    high = round(current + math.ceil(round((max(high, current) - current) / step, 6)) * step, 1)
    # A key that depends on the inputs puts the slider back after new numbers are sent.
    new_value = st.slider(options[name], low, high, current, step=step, format="%.1f",
                          key=f"whatif_{name}_{hash(tuple(person.items()))}")
    changed = dict(person, **{name: new_value})
    new_risk = float(load_explainer().predict(
        pd.DataFrame([changed], dtype=float))[0])
    change = round(new_risk * 100) - report["percent"]
    st.metric("Model estimate with this value", f"{round(new_risk * 100)} in 100",
              delta=f"{change:+d} points" if change else None, delta_color="inverse")
    st.caption("This shows how the model reacts. It does not prove that changing the number "
               "would change your real health by the same amount.")


def main() -> None:
    st.title("🩺 Diabetes Risk Explainer")
    st.write("Enter a few health numbers to get an estimate of diabetes risk, "
             "with the reasons in plain English.")
    st.info("**Educational project, not a diagnosis.** The model learned from adult women of "
            "Pima Native American heritage, so it may not fit you. Nothing you type is saved.")

    submitted, person = input_form()
    bmi_helper()
    if submitted:
        errors = plain_english.validate(person)
        if errors:
            st.session_state.pop("person", None)
            for text in errors:
                st.error(text)
        else:
            st.session_state["person"] = person

    person = st.session_state.get("person")
    if person:
        with st.spinner("Working out your result..."):
            explanation = explain(tuple(person.items()))
        report = plain_english.build_report(explanation, load_explainer().metadata)
        show_report(report)
        what_if(person, report)

    st.divider()
    st.caption("Data: Pima Indians Diabetes dataset (training) and CDC NHANES (outside check). "
               "Always talk to a qualified health professional about your health.")


main()
