import os
import warnings

import numpy as np
import pandas as pd
import pytest

import engine
import simulator
import train
from common import MIN_FACE_RATIO, WINDOW_S, SerialLink, WindowBuilder
from fakes import BASE_EAR, BASE_PITCH, CalibratedEstimator, Clock, Port, Source, Tracker, frames
from features import (CALIB_BASE, CALIB_FEATURES, CALIB_SUFFIX, CALIB_WINDOWS, FEATURE_SETS, MODEL_INPUTS, SessionCalibration,
                      add_session_calibration, calibrate_row, calibration_baseline)
from helpers import ROOT
from predictor import Predictor, load
from profiles import Profiles
from storage import Store
from test_sliding import stream

DATASET = os.path.join(ROOT, "data", "dataset_v2.csv")
MODEL = os.path.join(ROOT, "models", "shiftguard_model.joblib")
MODEL_FEATURES = FEATURE_SETS["wajah-terkalibrasi"]
CLOSED = BASE_EAR * 0.5


def modeling_branch_calibration(df, session_col):
    parts = []
    for _, s in df.groupby(session_col, sort=False):
        base = {f: float(s[f].iloc[:CALIB_WINDOWS].mean()) for f in CALIB_BASE}
        out = s.iloc[CALIB_WINDOWS:].copy()
        for f in CALIB_BASE:
            out[f + CALIB_SUFFIX] = out[f] - base[f]
        parts.append(out)
    return pd.concat(parts).reset_index(drop=True)


def engine_path(df):
    rows = []
    for _, s in df.groupby("session_id", sort=False):
        calibration = SessionCalibration()
        for i, row in enumerate(s.to_dict("records")):
            if not calibration.done:
                calibration.add((i + 1) * WINDOW_S, row)
                continue
            rows.append(calibrate_row(row, calibration.baseline))
    return rows


@pytest.fixture(scope="module")
def training():
    df, _ = train.load(DATASET)
    out, _ = add_session_calibration(df, "session_id")
    return df, out


def test_shared_function_gives_same_training_features_as_modeling_branch(training):
    df, out = training
    old = modeling_branch_calibration(df, "_group")
    assert (df["_group"] == df["session_id"]).all()
    assert out[MODEL_FEATURES].equals(old[MODEL_FEATURES])
    assert len(out) == len(df) - CALIB_WINDOWS * df["session_id"].nunique()


def test_engine_calibration_on_dataset_equals_training_features(training):
    df, out = training
    live = pd.DataFrame(engine_path(df))
    assert len(live) == len(out)
    assert live[MODEL_FEATURES].equals(out[MODEL_FEATURES])


def test_real_model_loads_and_gives_same_probabilities(training):
    df, out = training
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predictor = load(MODEL, MODEL_INPUTS)
        live = predictor.proba_many(engine_path(df))
        trained = predictor.proba_many(out.to_dict("records"))
    assert predictor.features == MODEL_FEATURES
    assert live == trained


def live_engine(cfg, store, step_s, user="A", profiles=None, fresh=False):
    cfg["status"]["step_s"] = step_s
    session_id = store.start_session(user, "uji", "uji", "live", step_s)
    predictor = Predictor(CalibratedEstimator(), MODEL_FEATURES, "uji")
    seen = []
    proba = predictor.proba
    predictor.proba = lambda row: seen.append(row) or proba(row)
    baseline = {"ear": BASE_EAR, "pitch": BASE_PITCH}
    eng = engine.Engine(predictor, store, engine.Actuator(SerialLink(Port())), cfg, session_id, baseline,
                        profiles=profiles, user=user, fresh=fresh)
    return eng, seen


@pytest.mark.parametrize("seed", range(4))
def test_engine_window_features_equal_training_features_for_same_windows(cfg, store, seed):
    eng, seen = live_engine(cfg, store, WINDOW_S)
    builder = WindowBuilder(BASE_EAR, BASE_PITCH)
    recorded = []
    for now, metrics in stream(seed, seconds=90.0):
        window = builder.add(now, metrics)
        if window is not None and window["face_ratio"] >= MIN_FACE_RATIO:
            recorded.append(window)
        eng.frame(now, metrics, {})
    dataset = pd.DataFrame(recorded).assign(session_id="S", label=0)
    expected, _ = add_session_calibration(dataset)
    assert len(seen) == len(expected) > 0
    assert Predictor(CalibratedEstimator(), MODEL_FEATURES, "uji").frame(seen).equals(expected[MODEL_FEATURES].astype(float))


def test_engine_waits_for_calibration_and_saves_it_to_profile(cfg, store):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    eng, seen = live_engine(cfg, store, 1.0, profiles=profiles, fresh=True)
    clock = Clock()
    for frame in frames(40) + frames(5, ear=CLOSED):
        eng.frame(clock(), frame["metrics"], {})
    windows = store.windows(eng.session_id)
    calibrating = windows["reason"].fillna("").str.startswith("Session start calibration")
    first = windows.index[~calibrating][0]
    assert calibrating[:first].all() and windows.loc[:first - 1, "p_safe"].isna().all()
    assert windows.loc[first:, "p_safe"].notna().all()
    assert len(eng.calibration.rows) == CALIB_WINDOWS
    assert "kalibrasi_sesi" in store.events(eng.session_id)["type"].tolist()
    assert profiles.load("A")["baseline"]["dkal"] == eng.calibration.baseline
    assert eng.state == 2 and seen[-1]["perclos_dkal"] > 0.5


def test_calibration_windows_do_not_overlap_when_engine_slides_every_second():
    calibration = SessionCalibration()
    window = {f: 0.0 for f in CALIB_BASE} | {"face_ratio": 1.0}
    accepted = []
    for now in np.arange(3.0, 60.0, 1.0):
        before = len(calibration.rows)
        calibration.add(now, window)
        if len(calibration.rows) > before:
            accepted.append(now)
    assert len(accepted) == CALIB_WINDOWS
    assert np.all(np.diff(accepted) >= WINDOW_S)


def test_calibration_skips_windows_without_face():
    calibration = SessionCalibration()
    window = {f: 1.0 for f in CALIB_BASE}
    for i in range(CALIB_WINDOWS):
        calibration.add(i * WINDOW_S, window | {"face_ratio": 0.2})
    assert not calibration.rows and not calibration.done


def test_session_baseline_equals_training_baseline():
    rows = pd.DataFrame({f: np.linspace(0.1, 0.9, CALIB_WINDOWS) * (i + 1) for i, f in enumerate(CALIB_BASE)})
    calibration = SessionCalibration()
    for i, row in enumerate(rows.assign(face_ratio=1.0).to_dict("records")):
        calibration.add(i * WINDOW_S, row)
    assert calibration.baseline == calibration_baseline(rows)


def serve(cfg, stream_frames, user="A"):
    profiles = Profiles(cfg["storage"]["profiles"])
    store = Store(cfg["storage"]["database"])
    return engine.serve(
        Predictor(CalibratedEstimator(), MODEL_FEATURES, "uji"), store, profiles, engine.Actuator(SerialLink(Port())),
        Source(stream_frames), Tracker(), cfg, user, clock=Clock(), pause=lambda seconds: None,
    ), profiles


def command(cfg, payload):
    def add():
        store = Store(cfg["storage"]["database"])
        store.add_command("readiness", payload)
        store.close()
    return add


def last_command(cfg):
    store = Store(cfg["storage"]["database"])
    status = store.query("SELECT status FROM commands ORDER BY id")["status"].iloc[-1]
    store.close()
    return status


def test_readiness_refused_when_profile_has_no_session_calibration(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    profiles.create("Budi")
    profiles.set_baseline("Budi", BASE_EAR, BASE_PITCH)
    serve(cfg, frames(3) + [command(cfg, {"user": "Budi"})] + frames(3))
    assert last_command(cfg).startswith("ditolak: profile Budi has no 30-second calibration")


def test_readiness_uses_calibration_from_profile(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    profiles.set_dkal("A", {f: 0.0 for f in CALIB_BASE})
    serve(cfg, frames(3) + [command(cfg, {"user": "A"})] + frames(64))
    store = Store(cfg["storage"]["database"])
    result = store.readiness("A").iloc[0]
    store.close()
    assert last_command(cfg) == "selesai" and result["verdict"] == "Siap"


def test_saved_baseline_keeps_profile_calibration(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    saved = {f: 0.5 for f in CALIB_BASE}
    profiles.set_dkal("A", saved)
    serve(cfg, frames(40))
    assert profiles.load("A")["baseline"]["dkal"] == saved


def test_replay_calibrates_each_session(store, cfg, tmp_path, explainer):
    rows = pd.read_csv(DATASET)
    rows = pd.concat([g.head(15) for _, g in rows.groupby("session_id", sort=False)])
    path = tmp_path / "dataset_v2.csv"
    rows.to_csv(path, index=False)
    predictor = Predictor(CalibratedEstimator(), MODEL_FEATURES, "uji")
    sid = simulator.run_replay(store, cfg, predictor, path, "Demo", speed=1.0, explainer=explainer, pause=lambda seconds: None)
    assert len(store.windows(sid)) == len(rows) - CALIB_WINDOWS * rows["session_id"].nunique()


def test_model_inputs_keep_feature_lists():
    assert MODEL_FEATURES == ["closure_carry_s", "yawn", "face_ratio"] + CALIB_FEATURES
    assert all(f in MODEL_INPUTS for f in MODEL_FEATURES)
