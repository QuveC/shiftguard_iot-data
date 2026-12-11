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
            raise ModelError(f"Kelas model harus 0, 1, 2 (SAFE, LELAH, BAHAYA), ditemukan {classes}.")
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
        raise ModelError("Daftar fitur model kosong. Simpan model sebagai dict berisi 'model', 'features', dan 'version'.")
    unknown = [name for name in features if name not in allowed]
    if unknown:
        raise ModelError(f"Fitur model tidak ada di features.py: {', '.join(unknown)}. Latih ulang dengan fungsi fitur yang sama.")
    if len(set(features)) != len(features):
        raise ModelError("Daftar fitur model berisi nama ganda.")


def check_missing_env(predictor):
    env = [name for name in predictor.features if name in ENV_KEYS]
    if not env:
        return
    row = {name: 0.5 for name in predictor.features} | {name: math.nan for name in env}
    try:
        values = predictor.proba(row)
    except Exception as error:
        raise ModelError(
            f"Model gagal memprediksi saat {', '.join(env)} kosong ({error}). "
            "Serial bisa terputus atau DHT gagal, jadi tambahkan imputer di pipeline model."
        ) from error
    if any(math.isnan(v) for v in values):
        raise ModelError("Model menghasilkan probabilitas NaN saat suhu, kelembapan, atau LDR kosong.")


def load(path, allowed):
    path = Path(path)
    if not path.is_file():
        raise ModelError(f"Model tidak ditemukan: {path}. Latih model dulu (lihat MODELING.md) lalu simpan di lokasi itu.")
    stored = joblib.load(path)
    if isinstance(stored, dict):
        if "model" not in stored:
            raise ModelError("File model berupa dict tetapi tidak punya kunci 'model'.")
        estimator, features, version = stored["model"], list(stored.get("features") or []), stored.get("version", path.stem)
    else:
        estimator, features, version = stored, list(getattr(stored, "feature_names_in_", [])), path.stem
    if not hasattr(estimator, "predict_proba"):
        raise ModelError("Model harus punya predict_proba.")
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
