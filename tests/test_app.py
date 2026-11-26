"""Run the Streamlit app without a browser."""
from streamlit.testing.v1 import AppTest

from src import config

APP = str(config.ROOT / "app" / "streamlit_app.py")


def run_with(**values):
    app = AppTest.from_file(APP, default_timeout=90).run()
    for key, value in values.items():
        app.number_input(key=key).set_value(value)
    app.button[0].click().run()
    assert not app.exception
    return app


def test_app_shows_a_result():
    app = run_with(Glucose=165.0, BMI=34.5, Age=48)
    assert any("risk: about" in box.value for box in app.error)
    assert len(app.metric) == 1


def test_app_asks_for_required_inputs():
    app = run_with(Glucose=120.0)
    messages = [box.value for box in app.error]
    assert "BMI is required." in messages and "Age is required." in messages
    assert len(app.metric) == 0
