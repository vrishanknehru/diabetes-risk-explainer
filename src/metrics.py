"""Evaluation metrics used by every experiment."""
import numpy as np
from sklearn import metrics as skm

from src import config


def evaluate(y_true, probability, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": skm.accuracy_score(y_true, predicted),
        "precision": skm.precision_score(y_true, predicted, zero_division=0),
        "recall": skm.recall_score(y_true, predicted, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": skm.f1_score(y_true, predicted, zero_division=0),
        "roc_auc": skm.roc_auc_score(y_true, probability),
        "pr_auc": skm.average_precision_score(y_true, probability),
        "brier": skm.brier_score_loss(y_true, probability),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def bootstrap_ci(y_true, probability, threshold: float, rounds: int = 2000) -> dict:
    """95% percentile intervals from resampling the test set with replacement."""
    rng = np.random.default_rng(config.SEED)
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    samples = []
    while len(samples) < rounds:
        index = rng.integers(0, len(y_true), len(y_true))
        if y_true[index].min() == y_true[index].max():
            continue
        samples.append(evaluate(y_true[index], probability[index], threshold))
    names = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "brier"]
    return {
        name: [float(np.percentile([s[name] for s in samples], q)) for q in (2.5, 97.5)]
        for name in names
    }


def threshold_for_sensitivity(y_true, probability, target: float) -> float:
    """Highest threshold that still catches at least `target` of the positive cases."""
    positives = np.sort(np.asarray(probability)[np.asarray(y_true) == 1])[::-1]
    needed = int(np.ceil(target * len(positives)))
    # Round down so the case that sets the threshold stays included.
    return float(np.floor(positives[needed - 1] * 1000) / 1000)
