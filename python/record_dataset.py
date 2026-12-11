import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime

import cv2

from common import (
    CALIBRATION_S, CAM_URL, COLUMNS, DATA_DIR, LABELS, MIN_FACE_RATIO, WINDOW_S,
    Calibrator, FaceTracker, SerialLink, VideoSource, WindowBuilder, put_text, require_model,
)

SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")
DEFAULT_OUT = os.path.join(DATA_DIR, "dataset_v2.csv")
DEFAULT_TARGET = 45
KEEPALIVE_S = 5.0
LDR_WAIT_S = 5.0
WARNING_SHOW_S = 2 * WINDOW_S
BAHAYA_MIN_PITCH = 0.12
SESSION_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
HELP = "0/1/2 = label   SPACE = record/pause   q = quit"
WARNINGS = {
    "safe_mata_tertutup": "SAFE label but eyes closed, press SPACE",
    "lelah_terlalu_lama": "Too long for DROWSY, this is DANGER behavior",
    "bahaya_belum_terlihat": "DANGER not visible yet",
}


def label_warning(label, features):
    if label == "0" and (features["perclos"] > 0.5 or features["longest_closure_s"] > 1.0):
        return "safe_mata_tertutup"
    if label == "1" and features["longest_closure_s"] > 1.5:
        return "lelah_terlalu_lama"
    if label == "2" and features["perclos"] < 0.2 and features["pitch_delta_max"] < BAHAYA_MIN_PITCH:
        return "bahaya_belum_terlihat"
    return None


def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 4)
    return value


class DatasetWriter:
    def __init__(self, path):
        self.path = path
        self.counts = {key: 0 for key in LABELS}
        self.sessions = set()
        self.next_id = 1
        has_data = os.path.isfile(path) and os.path.getsize(path) > 0
        if has_data:
            self.load_existing()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.file = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, COLUMNS)
        if not has_data:
            self.writer.writeheader()
            self.file.flush()

    def load_existing(self):
        with open(self.path, newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != COLUMNS:
                sys.exit(
                    f"Header {self.path} differs from the dataset v2 format.\n"
                    f"  in file : {','.join(reader.fieldnames or [])}\n"
                    f"  v2      : {','.join(COLUMNS)}\n"
                    "The v1 and v2 formats cannot be mixed. Use --out to a different file."
                )
            for row in reader:
                if row["label"] in self.counts:
                    self.counts[row["label"]] += 1
                self.sessions.add(row["session_id"])
                if row["window_id"].isdigit():
                    self.next_id = max(self.next_id, int(row["window_id"]) + 1)

    @property
    def total(self):
        return sum(self.counts.values())

    def require_new_session(self, session_id):
        if session_id in self.sessions:
            sys.exit(f"Session '{session_id}' already exists in {self.path}. Use another session name, e.g. {session_id}b.")

    def write(self, row):
        row["window_id"] = self.next_id
        self.writer.writerow({key: format_value(row.get(key)) for key in COLUMNS})
        self.file.flush()
        os.fsync(self.file.fileno())
        self.counts[str(row["label"])] += 1
        self.sessions.add(row["session_id"])
        self.next_id += 1
        return row["window_id"]

    def close(self):
        self.file.close()


class Recorder:
    def __init__(self, subject, session_id, writer, target=DEFAULT_TARGET, need_ldr=False):
        self.subject = subject
        self.session_id = session_id
        self.writer = writer
        self.target = target
        self.need_ldr = need_ldr
        self.calibration = Calibrator()
        self.ldr_values = []
        self.builder = None
        self.session_start = None
        self.calibrated_at = None
        self.label = "0"
        self.recording = False
        self.skip = 0
        self.counts = {key: 0 for key in LABELS}
        self.dropped = Counter()
        self.warnings = Counter()
        self.message = "Calibrating..."
        self.warning = None
        self.warning_until = 0.0

    @property
    def calibrated(self):
        return self.builder is not None

    @property
    def waiting_ldr(self):
        return self.calibration.done and not self.calibrated

    def frame(self, now, metrics, env):
        if not self.calibrated:
            self.calibrate(now, metrics, env)
            return None
        features = self.builder.add(now, metrics)
        if features is None or not self.recording:
            return None
        return self.close_window(now, features, env)

    def calibrate(self, now, metrics, env):
        if metrics is None:
            return
        if "LDR" in env:
            self.ldr_values.append(env["LDR"])
        if not self.calibration.done:
            self.calibration.add(metrics[0], metrics[2], now)
        if not self.calibration.done:
            return
        if self.need_ldr and not self.ldr_values and now - self.calibration.start < CALIBRATION_S + LDR_WAIT_S:
            return
        self.builder = WindowBuilder(self.calibration.base_ear, self.calibration.base_pitch)
        self.session_start = now
        self.calibrated_at = datetime.now().isoformat(timespec="seconds")
        self.message = "Calibration complete. Choose a label then press SPACE"

    def close_window(self, now, features, env):
        if self.skip:
            self.skip -= 1
            self.dropped["transisi"] += 1
            self.message = "Transition window dropped, the next one is recorded"
            return None
        if features["face_ratio"] < MIN_FACE_RATIO:
            self.dropped["wajah"] += 1
            self.message = f"Window dropped: face in only {features['face_ratio']:.0%} of frames"
            return None
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "subject": self.subject,
            "session_id": self.session_id,
            "session_s": round(now - self.session_start, 1),
            **features,
            "temp": env.get("TEMP"),
            "hum": env.get("HUM"),
            "ldr": env.get("LDR"),
            "label": int(self.label),
        }
        window_id = self.writer.write(row)
        self.counts[self.label] += 1
        self.message = f"Window #{window_id} saved ({LABELS[self.label][0]})"
        warning = label_warning(self.label, features)
        if warning:
            self.warnings[warning] += 1
            self.warning = WARNINGS[warning]
            self.warning_until = now + WARNING_SHOW_S
        return row

    def key(self, key):
        if not self.calibrated:
            return
        if key in LABELS and key != self.label:
            self.label = key
            self.builder.restart()
            self.skip = 1 if self.recording else 0
            self.message = f"Label {LABELS[key][0]}: 1 transition window dropped first"
        elif key == " ":
            self.recording = not self.recording
            self.builder.restart()
            self.skip = 1 if self.recording else 0
            self.message = "Recording: 1 transition window dropped first" if self.recording else "Paused"

    def active_warning(self, now):
        return self.warning if now < self.warning_until else None

    def info(self, source):
        written = sum(self.counts.values())
        return {
            "session_id": self.session_id,
            "subject": self.subject,
            "source": str(source),
            "calibrated_at": self.calibrated_at,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "baseline": {
                "ear": self.calibration.base_ear,
                "pitch": self.calibration.base_pitch,
                "ldr_median": statistics.median(self.ldr_values) if self.ldr_values else None,
            },
            "target_per_class": self.target,
            "rows": {LABELS[k][0]: v for k, v in self.counts.items()},
            "rows_total": written,
            "dropped": {"transisi": self.dropped["transisi"], "wajah": self.dropped["wajah"]},
            "warnings": {k: {"pesan": WARNINGS[k], "jendela": self.warnings[k]} for k in WARNINGS},
            "warning_total": sum(self.warnings.values()),
            "warning_ratio": round(sum(self.warnings.values()) / written, 3) if written else 0.0,
        }


def save_session(info, directory=None):
    directory = directory or SESSIONS_DIR
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{info['session_id']}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def draw(frame, recorder, env, connected, now):
    if not recorder.calibrated:
        put_text(frame, "CALIBRATION: look at the camera", 45, (255, 255, 255), 1.0, 2)
        put_text(frame, "neutral face, eyes open normally", 75)
        if recorder.waiting_ldr:
            put_text(frame, "waiting for LDR data from the ESP32...", 100, (0, 165, 255))
        return
    name, color = LABELS[recorder.label]
    status, status_color = ("REC", (0, 0, 255)) if recorder.recording else ("PAUSED", (200, 200, 200))
    put_text(frame, status, 50, status_color, 1.5, 3)
    put_text(frame, f"{recorder.label} {name}", 105, color, 1.8, 4)
    x = 10
    for key, (label_name, _) in LABELS.items():
        n = recorder.counts[key]
        text = f"{label_name} {n}/{recorder.target}"
        cv2.putText(frame, text, (x, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(frame, text, (x, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if n >= recorder.target else (255, 255, 255), 1)
        x += 170
    put_text(frame, f"Session {recorder.session_id}  |  total rows in file: {recorder.writer.total}", 165)
    if connected:
        put_text(frame, f"Temp {env.get('TEMP', float('nan')):.1f}  Hum {env.get('HUM', float('nan')):.0f}  LDR {env.get('LDR', float('nan')):.0f}", 190)
    else:
        put_text(frame, "ESP32 serial not connected: temp/hum/ldr empty", 190, (0, 165, 255))
    put_text(frame, recorder.message, 215, (255, 255, 0))
    warning = recorder.active_warning(now)
    if warning:
        put_text(frame, warning, 260, (0, 0, 255), 0.75, 2)
    put_text(frame, HELP, frame.shape[0] - 15, (255, 255, 255), 0.55)


def run(recorder, source, tracker, link, source_name="", clock=time.monotonic):
    last_keepalive = None
    while True:
        frame = source.read()
        if frame is None:
            print("The camera stopped sending frames.")
            break
        now = clock()
        frame, metrics = tracker.process(frame, now)
        env = link.poll()
        if last_keepalive is None or now - last_keepalive >= KEEPALIVE_S:
            link.send("0")
            last_keepalive = now
        was_calibrated = recorder.calibrated
        before = (sum(recorder.counts.values()), sum(recorder.dropped.values()))
        recorder.frame(now, metrics, env)
        if recorder.calibrated and not was_calibrated:
            base = recorder.calibration
            print(f"Calibration complete: EAR {base.base_ear:.3f}, pitch {base.base_pitch:.3f}")
        if recorder.calibrated and (not was_calibrated or before != (sum(recorder.counts.values()), sum(recorder.dropped.values()))):
            save_session(recorder.info(source_name))
        draw(frame, recorder, env, link.connected, now)
        cv2.imshow("ShiftGuard - Record Dataset v2", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key != 0xFF:
            recorder.key(chr(key))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Record the ShiftGuard v2 dataset per 3-second window.")
    parser.add_argument("--subject", required=True, help="ID of the person being recorded, e.g. A")
    parser.add_argument("--session", required=True, help="unique session ID, e.g. A_S1")
    parser.add_argument("--source", default=CAM_URL, help="stream URL or webcam index (e.g. 0)")
    parser.add_argument("--out", default=DEFAULT_OUT, help="destination CSV file (appended)")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET, help="target rows per class for this session")
    args = parser.parse_args(argv)
    if not SESSION_PATTERN.match(args.session):
        parser.error("--session may only contain letters, numbers, _ and -")
    return args


def main(argv=None):
    args = parse_args(argv)
    require_model()
    writer = DatasetWriter(args.out)
    writer.require_new_session(args.session)
    link = SerialLink.open()
    recorder = Recorder(args.subject, args.session, writer, args.target, need_ldr=link.connected)
    source = tracker = None
    try:
        link.send("0")
        source = VideoSource(args.source)
        tracker = FaceTracker()
        run(recorder, source, tracker, link, args.source)
    finally:
        link.close()
        writer.close()
        if tracker is not None:
            tracker.close()
        if source is not None:
            source.release()
        cv2.destroyAllWindows()
        if recorder.calibrated:
            path = save_session(recorder.info(args.source))
            print(f"Session summary: {path}")
        print(f"Session {args.session}: " + ", ".join(f"{LABELS[k][0]}={v}" for k, v in recorder.counts.items()))
        print(f"Total {args.out}: {writer.total} rows")


if __name__ == "__main__":
    main()
