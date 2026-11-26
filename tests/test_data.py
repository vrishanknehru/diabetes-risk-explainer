"""Cleaning and labelling rules. These tests need no downloaded data."""
import inspect

import numpy as np
import pandas as pd

from src import config, preprocess


def toy_frame(rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.uniform(1, 100, size=(rows, len(config.ALL_FEATURES))), columns=config.ALL_FEATURES)
    frame[config.TARGET] = [1] * (rows // 4) + [0] * (rows - rows // 4)
    return frame


def test_impossible_zeros_become_missing():
    frame = pd.DataFrame({name: [0.0, 5.0] for name in config.ALL_FEATURES})
    cleaned = preprocess.mark_missing(frame)
    for name in config.ZERO_IS_MISSING:
        assert np.isnan(cleaned.loc[0, name])
        assert cleaned.loc[1, name] == 5.0


def test_real_zeros_are_kept():
    frame = pd.DataFrame({name: [0.0] for name in config.ALL_FEATURES})
    cleaned = preprocess.mark_missing(frame)
    assert cleaned.loc[0, "Pregnancies"] == 0


def test_mark_missing_leaves_the_original_alone():
    frame = pd.DataFrame({"Glucose": [0.0]})
    preprocess.mark_missing(frame)
    assert frame.loc[0, "Glucose"] == 0


def test_split_is_disjoint_stratified_and_repeatable():
    frame = toy_frame()
    X_train, X_test, y_train, y_test = preprocess.split_pima(frame)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_test) == len(frame)
    assert abs(y_train.mean() - y_test.mean()) < 0.05
    again = preprocess.split_pima(frame)[1]
    assert list(again.index) == list(X_test.index)


def test_nhanes_label_cannot_see_the_two_hour_glucose():
    parameters = list(inspect.signature(preprocess.build_nhanes_label).parameters)
    assert parameters == ["hba1c", "told_diabetes"]


def test_nhanes_label_rules():
    hba1c = pd.Series([7.0, 6.5, 6.4, 5.0, np.nan, np.nan, 5.0, 5.0])
    told = pd.Series([2, 2, 2, 1, 1, 2, np.nan, 3])
    label = preprocess.build_nhanes_label(hba1c, told)
    expected = pd.Series([1, 1, 0, 1, 1, np.nan, 0, 0], dtype=float)
    pd.testing.assert_series_equal(label, expected)
