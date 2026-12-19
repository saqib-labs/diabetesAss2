"""Loads the saved model + scaler once and exposes a predict function."""
import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
CLASS_NAMES = {0: "Non-diabetic", 1: "Diabetic"}


class ModelService:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.info: dict = {}
        self.load_error: str | None = None

    def load(self):
        try:
            self.model = joblib.load(MODEL_DIR / "random_forest.joblib")
            self.scaler = joblib.load(MODEL_DIR / "min_max_scaler.joblib")
            self.info = json.loads((MODEL_DIR / "model_info.json").read_text())
            self.load_error = None
        except Exception as exc:  # file missing, version mismatch, etc.
            self.model = self.scaler = None
            self.load_error = str(exc)

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.scaler is not None

    @property
    def feature_names(self) -> list[str]:
        return list(self.scaler.feature_names_in_)

    def predict(self, data: dict) -> dict:
        # Build a one-row DataFrame in the same column order used in training
        row = pd.DataFrame([data])[self.feature_names]
        scaled = pd.DataFrame(self.scaler.transform(row), columns=self.feature_names)
        pred = int(self.model.predict(scaled)[0])
        proba = float(self.model.predict_proba(scaled)[0][list(self.model.classes_).index(1)])
        return {
            "model_name": self.info.get("model_name", "Random Forest Classifier"),
            "prediction": pred,
            "predicted_class": CLASS_NAMES[pred],
            "probability_diabetic": round(proba, 4),
        }


service = ModelService()
