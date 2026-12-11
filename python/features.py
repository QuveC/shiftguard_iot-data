from collections import deque

import pandas as pd

from common import (
    CLOSURE_CARRY_MAX_S,
    ENV_FEATURES,
    FACE_FEATURES,
    FEATURES,
    MIN_FACE_RATIO,
    WINDOW_S,
    eye_closed,
    extract_window,
    mouth_open,
)

__all__ = [
    "ENV_FEATURES", "FACE_FEATURES", "FEATURES", "MIN_FACE_RATIO", "WINDOW_S", "SlidingWindow", "with_env",
    "CLASSES", "FORBIDDEN", "CALIB_WINDOWS", "CALIB_SUFFIX", "CALIB_BASE", "CALIB_FEATURES", "FEATURE_SETS",
    "calibration_baseline", "apply_calibration", "add_session_calibration", "check_columns", "check_bundle_features",
    "MODEL_INPUTS", "needs_calibration", "calibrated_values", "calibrate_row", "SessionCalibration",
]

CLASSES = {0: "SAFE", 1: "DROWSY", 2: "DANGER"}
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


MODEL_INPUTS = FEATURES + CALIB_FEATURES


def needs_calibration(features):
    return any(f in CALIB_FEATURES for f in features)


def calibration_baseline(calib_rows):
    if len(calib_rows) < CALIB_WINDOWS:
        raise ValueError(f"Calibration needs {CALIB_WINDOWS} windows, only {len(calib_rows)} available")
    return {f: float(calib_rows[f].iloc[:CALIB_WINDOWS].mean()) for f in CALIB_BASE}


def calibrated_values(values, baseline):
    return {f + CALIB_SUFFIX: values[f] - baseline[f] for f in CALIB_BASE}


def apply_calibration(rows, baseline):
    return rows.assign(**calibrated_values(rows, baseline))


def calibrate_row(row, baseline):
    return {**row, **calibrated_values(row, baseline)}


class SessionCalibration:
    def __init__(self, windows=CALIB_WINDOWS, spacing_s=WINDOW_S, min_face_ratio=MIN_FACE_RATIO):
        self.windows = windows
        self.spacing_s = spacing_s
        self.min_face_ratio = min_face_ratio
        self.rows = []
        self.last = None
        self.baseline = None

    @property
    def done(self):
        return self.baseline is not None

    def add(self, now, features):
        if self.done or features["face_ratio"] < self.min_face_ratio:
            return self.done
        if self.last is not None and now - self.last < self.spacing_s - 1e-6:
            return False
        self.rows.append({f: features[f] for f in CALIB_BASE})
        self.last = now
        if len(self.rows) >= self.windows:
            self.baseline = calibration_baseline(pd.DataFrame(self.rows, columns=CALIB_BASE))
        return self.done


def add_session_calibration(df, session_col="session_id"):
    parts, baselines = [], {}
    for sid, s in df.groupby(session_col, sort=False):
        calib = s.iloc[:CALIB_WINDOWS]
        if "label" in s and (calib["label"] != 0).any():
            raise ValueError(f"The first {CALIB_WINDOWS} windows of session {sid} must be SAFE for calibration")
        baselines[str(sid)] = calibration_baseline(calib)
        parts.append(apply_calibration(s.iloc[CALIB_WINDOWS:], baselines[str(sid)]))
    return pd.concat(parts).reset_index(drop=True), baselines


def check_columns(columns, features):
    leaked = [f for f in features if f in FORBIDDEN]
    if leaked:
        raise ValueError(f"Forbidden columns used as features: {leaked}")
    missing = [f for f in features if f not in columns]
    if missing:
        raise ValueError(f"Feature columns missing from the data: {missing}")


def check_bundle_features(bundle, live_features):
    expected = list(bundle["features"])
    if list(live_features) != expected:
        raise ValueError(
            f"Engine feature order does not match the model.\nModel : {expected}\nEngine: {list(live_features)}"
        )
    return expected


def with_env(features, env):
    return {**features, "temp": env.get("TEMP"), "hum": env.get("HUM"), "ldr": env.get("LDR")}


def carry(now, since):
    return 0.0 if since is None else min(now - since, CLOSURE_CARRY_MAX_S)


class SlidingWindow:
    def __init__(self, base_ear, base_pitch, step_s=1.0, window_s=WINDOW_S):
        self.base_ear = base_ear
        self.base_pitch = base_pitch
        self.step_s = step_s
        self.window_s = window_s
        self.samples = deque()
        self.starts = deque()
        self.eye_since = None
        self.mouth_since = None

    def add(self, now, metrics):
        results = []
        while self.starts and now - self.starts[0][0] >= self.window_s:
            start, eye_carry, mouth_carry = self.starts.popleft()
            window = [(t, m) for t, m in self.samples if start <= t < now]
            results.append(extract_window(window, now, self.base_ear, self.base_pitch, eye_carry, mouth_carry))
        closed, yawning = eye_closed(metrics, self.base_ear), mouth_open(metrics)
        if not self.starts or now - self.starts[-1][0] >= self.step_s:
            self.starts.append((now, carry(now, self.eye_since if closed else None), carry(now, self.mouth_since if yawning else None)))
        self.eye_since = (now if self.eye_since is None else self.eye_since) if closed else None
        self.mouth_since = (now if self.mouth_since is None else self.mouth_since) if yawning else None
        self.samples.append((now, metrics))
        oldest = self.starts[0][0]
        while self.samples and self.samples[0][0] < oldest:
            self.samples.popleft()
        return results
