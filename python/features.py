import pandas as pd

from common import ENV_FEATURES, FACE_FEATURES, WINDOW_S

CLASSES = {0: "SAFE", 1: "LELAH", 2: "BAHAYA"}
FORBIDDEN = ["timestamp", "subject", "session_id", "window_id", "session_s", "label"]

CALIB_WINDOWS = 10
CALIB_SUFFIX = "_dkal"
CALIB_BASE = [
    "ear_mean",
    "ear_min",
    "ear_std",
    "ear_rel_mean",
    "perclos",
    "blink_count",
    "longest_closure_s",
    "mar_mean",
    "mar_max",
    "pitch_mean",
    "pitch_delta_max",
]
CALIB_FEATURES = [f + CALIB_SUFFIX for f in CALIB_BASE]

FEATURE_SETS = {
    "wajah": FACE_FEATURES,
    "wajah-terkalibrasi": [f for f in FACE_FEATURES if f not in CALIB_BASE] + CALIB_FEATURES,
    "wajah+lingkungan": FACE_FEATURES + ENV_FEATURES,
    "lingkungan": ENV_FEATURES,
}


def calibration_baseline(calib_rows):
    if len(calib_rows) < CALIB_WINDOWS:
        raise ValueError(f"Kalibrasi butuh {CALIB_WINDOWS} jendela, baru ada {len(calib_rows)}")
    return {f: float(calib_rows[f].iloc[:CALIB_WINDOWS].mean()) for f in CALIB_BASE}


def apply_calibration(rows, baseline):
    out = rows.copy()
    for f in CALIB_BASE:
        out[f + CALIB_SUFFIX] = out[f] - baseline[f]
    return out


def add_session_calibration(df, session_col="session_id"):
    parts, baselines = [], {}
    for sid, s in df.groupby(session_col, sort=False):
        calib = s.iloc[:CALIB_WINDOWS]
        if "label" in s and (calib["label"] != 0).any():
            raise ValueError(f"{CALIB_WINDOWS} jendela pertama sesi {sid} harus SAFE untuk kalibrasi")
        baselines[str(sid)] = calibration_baseline(calib)
        parts.append(apply_calibration(s.iloc[CALIB_WINDOWS:], baselines[str(sid)]))
    return pd.concat(parts).reset_index(drop=True), baselines


def check_columns(columns, features):
    leaked = [f for f in features if f in FORBIDDEN]
    if leaked:
        raise ValueError(f"Kolom terlarang dipakai sebagai fitur: {leaked}")
    missing = [f for f in features if f not in columns]
    if missing:
        raise ValueError(f"Kolom fitur tidak ada di data: {missing}")


def check_bundle_features(bundle, live_features):
    expected = list(bundle["features"])
    if list(live_features) != expected:
        raise ValueError(
            f"Urutan fitur engine tidak cocok dengan model.\nModel : {expected}\nEngine: {list(live_features)}"
        )
    return expected
