"""Loads the saved model once and turns one animal profile into a prediction."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from .features import add_features, prepare

MODEL_DIR = Path(__file__).parent / "model"

# Load the trained model, scaler and column list once, when the server starts
bundle = joblib.load(MODEL_DIR / "adoption_model.joblib")
meta = json.loads((MODEL_DIR / "metadata.json").read_text())


def metadata():
    return meta


def band(p):
    return "high" if p >= 0.65 else "moderate" if p >= 0.40 else "low"


def predict(profile: dict) -> dict:
    row = dict(profile)
    row["intake_datetime"] = row.get("intake_datetime") or datetime.now().isoformat(timespec="seconds")
    row["prior_intakes"] = row.get("prior_intakes") or 0
    row["name"] = row.get("name") or ""
    features = add_features(pd.DataFrame([row]))
    X = prepare(features, bundle)
    p = float(bundle["model"].predict_proba(X)[0, 1])
    return {
        "adoption_probability": round(p, 4),
        "likelihood": band(p),
        "predicted_outcome": "Adopted" if p >= 0.5 else "Not adopted",
        "engineered_features": {k: (v.item() if hasattr(v, "item") else v) for k, v in features.iloc[0].items()},
        "model": meta["model"],
    }
