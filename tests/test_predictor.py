import os

import joblib
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import ENV_FEATURES, FACE_FEATURES, FEATURES
from helpers import ROOT
from predictor import ModelError, load


@pytest.fixture(scope="module")
def data():
    frame = pd.read_csv(os.path.join(ROOT, "data", "dataset_v2.csv"))
    return frame[FEATURES], frame["label"]


def fit(x, y, imputer=True):
    steps = ([SimpleImputer(strategy="median")] if imputer else []) + [StandardScaler(), LogisticRegression(max_iter=3000)]
    return make_pipeline(*steps).fit(x, y)


def save(tmp_path, stored):
    path = tmp_path / "model.joblib"
    joblib.dump(stored, path)
    return path


def test_loads_dict_model(tmp_path, data):
    x, y = data
    predictor = load(save(tmp_path, {"model": fit(x, y), "features": FEATURES, "version": "uji-1"}), FEATURES)
    proba = predictor.proba(x.iloc[0].to_dict())
    assert predictor.version == "uji-1"
    assert sum(proba) == pytest.approx(1.0) and len(proba) == 3


def test_loads_bare_pipeline_using_feature_names(tmp_path, data):
    x, y = data
    assert load(save(tmp_path, fit(x, y)), FEATURES).features == FEATURES


def test_face_only_model_ignores_env(tmp_path, data):
    x, y = data
    predictor = load(save(tmp_path, {"model": fit(x[FACE_FEATURES], y, imputer=False), "features": FACE_FEATURES}), FEATURES)
    row = {**x.iloc[0].to_dict(), **dict.fromkeys(ENV_FEATURES)}
    assert sum(predictor.proba(row)) == pytest.approx(1.0)


def test_missing_model_file(tmp_path):
    with pytest.raises(ModelError, match="Model not found"):
        load(tmp_path / "tidak_ada.joblib", FEATURES)


def test_unknown_feature_is_rejected(tmp_path, data):
    x, y = data
    leaky = x.assign(session_s=1.0)
    with pytest.raises(ModelError, match="session_s"):
        load(save(tmp_path, {"model": fit(leaky, y), "features": list(leaky.columns)}), FEATURES)


def test_model_that_cannot_handle_missing_env_is_rejected(tmp_path, data):
    x, y = data
    with pytest.raises(ModelError, match="imputer"):
        load(save(tmp_path, {"model": fit(x, y, imputer=False), "features": FEATURES}), FEATURES)


def test_wrong_classes_are_rejected(tmp_path, data):
    x, y = data
    with pytest.raises(ModelError, match="Model classes"):
        load(save(tmp_path, {"model": fit(x, y.clip(upper=1)), "features": FEATURES}), FEATURES)
