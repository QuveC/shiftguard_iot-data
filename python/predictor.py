import json
import math
from pathlib import Path

import joblib
import pandas as pd

CLASSES = (0, 1, 2)
ENV_KEYS = ("temp", "hum", "ldr")


class ModelError(Exception):
    pass


class Predictor:
    def __init__(self, estimator, features, version):
        self.estimator = estimator
        self.features = list(features)
        self.version = str(version)
        classes = [int(c) for c in getattr(estimator, "classes_", [])]
        if sorted(classes) != list(CLASSES):
            raise ModelError(f"Model classes must be 0, 1, 2 (SAFE, DROWSY, DANGER), found {classes}.")
        self.order = [classes.index(c) for c in CLASSES]

    def frame(self, rows):
        data = pd.DataFrame([{name: row.get(name) for name in self.features} for row in rows], columns=self.features)
        return data.astype(float)

    def proba_many(self, rows):
        raw = self.estimator.predict_proba(self.frame(rows))
        return [[float(p[i]) for i in self.order] for p in raw]

    def proba(self, row):
        return self.proba_many([row])[0]


def check_features(features, allowed):
    if not features:
        raise ModelError("The model feature list is empty. Save the model as a dict containing 'model', 'features', and 'version'.")
    unknown = [name for name in features if name not in allowed]
    if unknown:
        raise ModelError(f"Model features are not defined in features.py: {', '.join(unknown)}. Retrain with the same feature functions.")
    if len(set(features)) != len(features):
        raise ModelError("The model feature list contains duplicate names.")


def check_missing_env(predictor):
    env = [name for name in predictor.features if name in ENV_KEYS]
    if not env:
        return
    row = {name: 0.5 for name in predictor.features} | {name: math.nan for name in env}
    try:
        values = predictor.proba(row)
    except Exception as error:
        raise ModelError(
            f"The model failed to predict when {', '.join(env)} was empty ({error}). "
            "The serial link may be disconnected or the DHT failed, so add an imputer to the model pipeline."
        ) from error
    if any(math.isnan(v) for v in values):
        raise ModelError("The model produced NaN probabilities when temperature, humidity, or LDR was empty.")


def load(path, allowed):
    path = Path(path)
    if not path.is_file():
        raise ModelError(f"Model not found: {path}. Train the model first (see MODELING.md) then save it at that location.")
    stored = joblib.load(path)
    if isinstance(stored, dict):
        if "model" not in stored:
            raise ModelError("The model file is a dict but has no 'model' key.")
        estimator, features, version = stored["model"], list(stored.get("features") or []), stored.get("version", path.stem)
    else:
        estimator, features, version = stored, list(getattr(stored, "feature_names_in_", [])), path.stem
    if not hasattr(estimator, "predict_proba"):
        raise ModelError("The model must have predict_proba.")
    check_features(features, allowed)
    predictor = Predictor(estimator, features, version)
    check_missing_env(predictor)
    return predictor


def load_card(path):
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)
