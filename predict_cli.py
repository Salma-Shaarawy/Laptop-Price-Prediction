"""Predict from a JSON object on stdin using the packaged model."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from laptop_price_artifacts.preprocessing import prepare_laptop_features

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    raw = pd.DataFrame([json.load(sys.stdin)])
    engineered = prepare_laptop_features(raw)
    model = joblib.load(ROOT / "laptop_price_artifacts" / "model.pkl")
    print(json.dumps({"price": float(model.predict(engineered)[0])}))
