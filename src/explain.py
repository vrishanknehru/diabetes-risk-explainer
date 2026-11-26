"""Step 7: per-person explanations with SHAP.

SHAP is applied to the final calibrated probability, so the numbers are in plain
percentage points and add up:  typical risk + sum of contributions = your risk.
Inputs that were not provided take no part in the explanation.
"""
import numpy as np
import pandas as pd
import shap


class Explainer:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.background = bundle["background"]
        self.metadata = bundle["metadata"]
        self.features = self.metadata["features"]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(frame[self.features])[:, 1]

    def explain(self, person: dict) -> dict:
        """person maps feature name -> number, or None / missing if unknown."""
        row = {f: person.get(f) for f in self.features}
        known = [f for f in self.features if row[f] is not None and not pd.isna(row[f])]
        if not known:
            raise ValueError("at least one input is required")
        unknown = [f for f in self.features if f not in known]
        full_row = pd.DataFrame(
            [{f: (row[f] if f in known else np.nan) for f in self.features}], dtype=float)

        def predict_known(values: np.ndarray) -> np.ndarray:
            frame = pd.DataFrame(values, columns=known)
            for feature in unknown:
                frame[feature] = np.nan
            return self.predict(frame)

        masker = shap.maskers.Independent(
            self.background[known].to_numpy(float), max_samples=len(self.background))
        explainer = shap.explainers.Exact(predict_known, masker)
        result = explainer(full_row[known].to_numpy(float), silent=True)
        return {
            "risk": float(self.predict(full_row)[0]),
            "typical_risk": float(np.ravel(result.base_values)[0]),
            "contributions": {f: float(v) for f, v in zip(known, result.values[0])},
            "not_provided": unknown,
            "values": {f: float(row[f]) for f in known},
        }
