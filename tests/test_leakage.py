"""Imputation and scaling must be learned from the training rows only."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.metrics import evaluate, threshold_for_sensitivity
from src.models import make_imputer, make_pipeline, search_spaces


def test_every_model_imputes_and_scales_inside_its_pipeline():
    for name, (model, _, _) in search_spaces().items():
        steps = [step for step, _ in make_pipeline(model).steps]
        assert steps == ["impute", "scale", "model"], name


def test_imputer_and_scaler_learn_from_training_rows_only():
    train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0], "b": [10.0, 20.0, 30.0, 40.0]})
    unseen = pd.DataFrame({"a": [1000.0, np.nan], "b": [1000.0, 1000.0]})
    pipeline = make_pipeline(LogisticRegression()).fit(train, [0, 0, 1, 1])
    pipeline.predict_proba(unseen)

    assert list(pipeline.named_steps["impute"].statistics_) == [2.0, 25.0]
    np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, [2.0, 25.0])


def test_unknown_imputer_is_rejected():
    with pytest.raises(ValueError):
        make_imputer("mean-of-everything")


def test_threshold_reaches_the_target_sensitivity():
    y = np.array([1] * 10 + [0] * 10)
    probability = np.concatenate([np.linspace(0.2, 0.9, 10), np.linspace(0.05, 0.6, 10)])
    threshold = threshold_for_sensitivity(y, probability, 0.8)
    assert evaluate(y, probability, threshold)["recall"] >= 0.8
    assert evaluate(y, probability, threshold + 0.002)["recall"] < 0.8
