import math
import os
import statistics
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_PATH = os.path.join(ROOT, "models", "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

PORT = "COM7"
BAUD = 115200
SERIAL_BOOT_S = 2.0
CAM_URL = "http://192.168.4.1:81/stream"
RECONNECT_TRIES = 5
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 3000

CALIBRATION_S = 3.0
EYE_CLOSED_RATIO = 0.7
YAWN_MAR = 0.6
YAWN_S = 1.5
WINDOW_S = 3.0
MIN_FACE_RATIO = 0.5
BLINK_MAX_S = 1.0
CLOSURE_CARRY_MAX_S = 10.0

RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (13, 14, 78, 308)
NOSE, CHIN, EYE_A, EYE_B = 1, 152, 33, 263
LABELS = {"0": ("SAFE", (0, 200, 0)), "1": ("DROWSY", (0, 220, 255)), "2": ("DANGER", (0, 0, 255))}

FACE_FEATURES = [
    "ear_mean", "ear_min", "ear_std", "ear_rel_mean", "perclos", "blink_count", "longest_closure_s",
    "closure_carry_s", "mar_mean", "mar_max", "yawn", "pitch_mean", "pitch_delta_max", "face_ratio",
]
ENV_FEATURES = ["temp", "hum", "ldr"]
FEATURES = FACE_FEATURES + ENV_FEATURES
META = ["timestamp", "subject", "session_id", "window_id", "session_s"]
COLUMNS = META + FEATURES + ["label"]


def require_model():
    if os.path.isfile(MODEL_PATH):
        return
    sys.exit(
        f"Face model not found: {MODEL_PATH}\n"
        f"The laptop is offline while connected to ShiftGuard-CAM, so the model cannot be downloaded automatically.\n"
        f"Connect to the regular internet, download from:\n  {MODEL_URL}\n"
        f"then save it as {MODEL_PATH}"
    )


def eye_ratio(p, idx):
    a, b, c, d, e, f = (p[i] for i in idx)
    return (math.dist(b, f) + math.dist(c, e)) / (2 * math.dist(a, d) + 1e-6)


def face_metrics(landmarks, width, height):
    p = [(l.x * width, l.y * height) for l in landmarks]
    ear = (eye_ratio(p, RIGHT_EYE) + eye_ratio(p, LEFT_EYE)) / 2
    top, bottom, left, right = (p[i] for i in MOUTH)
    mar = math.dist(top, bottom) / (math.dist(left, right) + 1e-6)
    eye_y = (p[EYE_A][1] + p[EYE_B][1]) / 2
    pitch = (p[NOSE][1] - eye_y) / (p[CHIN][1] - eye_y + 1e-6)
    return ear, mar, pitch


class FaceTracker:
    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.last_ms = -1

    def process(self, frame, now):
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        self.last_ms = max(int(now * 1000), self.last_ms + 1)
        result = self.landmarker.detect_for_video(image, self.last_ms)
        if not result.face_landmarks:
            return frame, None
        height, width = frame.shape[:2]
        return frame, face_metrics(result.face_landmarks[0], width, height)

    def close(self):
        self.landmarker.close()


class Timer:
    def __init__(self):
        self.start = None

    def update(self, active, now):
        if not active:
            self.start = None
            return 0.0
        if self.start is None:
            self.start = now
        return now - self.start


class Calibrator:
    def __init__(self):
        self.samples = []
        self.start = None
        self.base_ear = None
        self.base_pitch = None

    @property
    def done(self):
        return self.base_ear is not None

    def add(self, ear, pitch, now):
        if self.start is None:
            self.start = now
        self.samples.append((ear, pitch))
        if now - self.start >= CALIBRATION_S:
            ears = sorted(s[0] for s in self.samples)
            pitches = sorted(s[1] for s in self.samples)
            self.base_ear = ears[len(ears) // 2]
            self.base_pitch = pitches[len(pitches) // 2]
        return self.done


def eye_closed(metrics, base_ear):
    return metrics is not None and metrics[0] < base_ear * EYE_CLOSED_RATIO


def mouth_open(metrics):
    return metrics is not None and metrics[1] > YAWN_MAR


class RunTracker:
    def __init__(self):
        self.since = None

    def carry(self, now, active):
        if not active or self.since is None:
            return 0.0
        return min(now - self.since, CLOSURE_CARRY_MAX_S)

    def update(self, now, active):
        if not active:
            self.since = None
        elif self.since is None:
            self.since = now


def runs(times, flags, end):
    result = []
    start = None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            result.append((start, times[i] - times[start], True))
            start = None
    if start is not None:
        result.append((start, end - times[start], False))
    return result


def extract_window(samples, end, base_ear, base_pitch, eye_carry=0.0, mouth_carry=0.0):
    times = [t for t, _ in samples]
    faces = [m for _, m in samples if m is not None]
    closed = [eye_closed(m, base_ear) for _, m in samples]
    features = dict.fromkeys(FACE_FEATURES)
    features["face_ratio"] = len(faces) / len(samples)
    if not faces:
        return features
    ears = [m[0] for m in faces]
    mars = [m[1] for m in faces]
    pitches = [m[2] for m in faces]
    eye_runs = runs(times, closed, end)
    mouth_runs = runs(times, [mouth_open(m) for _, m in samples], end)
    ear_mean = statistics.fmean(ears)
    features.update(
        ear_mean=ear_mean,
        ear_min=min(ears),
        ear_std=statistics.pstdev(ears),
        ear_rel_mean=ear_mean / base_ear,
        perclos=sum(closed) / len(faces),
        blink_count=sum(ended and d + (eye_carry if i == 0 else 0.0) < BLINK_MAX_S for i, d, ended in eye_runs),
        longest_closure_s=min(max((d for _, d, _ in eye_runs), default=0.0), WINDOW_S),
        closure_carry_s=eye_carry if closed[0] else 0.0,
        mar_mean=statistics.fmean(mars),
        mar_max=max(mars),
        yawn=int(any(d + (mouth_carry if i == 0 else 0.0) >= YAWN_S for i, d, _ in mouth_runs)),
        pitch_mean=statistics.fmean(pitches),
        pitch_delta_max=max(pitches) - base_pitch,
    )
    return features


class WindowBuilder:
    def __init__(self, base_ear, base_pitch):
        self.base_ear = base_ear
        self.base_pitch = base_pitch
        self.eyes = RunTracker()
        self.mouth = RunTracker()
        self.restart()

    def restart(self):
        self.samples = []
        self.eye_carry = 0.0
        self.mouth_carry = 0.0

    def add(self, now, metrics):
        result = None
        if self.samples and now - self.samples[0][0] >= WINDOW_S:
            result = extract_window(self.samples, now, self.base_ear, self.base_pitch, self.eye_carry, self.mouth_carry)
            self.samples = []
        closed, yawning = eye_closed(metrics, self.base_ear), mouth_open(metrics)
        if not self.samples:
            self.eye_carry = self.eyes.carry(now, closed)
            self.mouth_carry = self.mouth.carry(now, yawning)
        self.eyes.update(now, closed)
        self.mouth.update(now, yawning)
        self.samples.append((now, metrics))
        return result


def parse_env_line(line, env):
    parts = line.split(",")
    if parts[0] == "DHT_FAIL":
        env.pop("TEMP", None)
        env.pop("HUM", None)
        parts = parts[1:]
    elif not line.startswith("TEMP:"):
        return
    try:
        values = {key: float(value) for key, value in (part.split(":") for part in parts)}
    except ValueError:
        return
    env.update(values)


class SerialLink:
    def __init__(self, port=None):
        self.port = port
        self.env = {}

    @classmethod
    def open(cls, name=PORT, baud=BAUD):
        try:
            import serial

            port = serial.Serial(name, baud, timeout=0.2, write_timeout=1.0)
        except Exception as error:
            print("=" * 60)
            print(f"WARNING: serial {name} is not available ({error}).")
            print("Continuing without the ESP32: temp/hum/ldr are empty, actuators are not controlled.")
            print("=" * 60)
            return cls()
        time.sleep(SERIAL_BOOT_S)
        return cls(port)

    @property
    def connected(self):
        return self.port is not None

    def poll(self):
        if self.port is None:
            return self.env
        while self.port.in_waiting:
            line = self.port.readline().decode(errors="ignore").strip()
            parse_env_line(line, self.env)
        return self.env

    def send(self, state):
        if self.port is not None:
            self.port.write(state.encode())

    def close(self):
        if self.port is None:
            return
        try:
            self.port.write(b"0")
            self.port.flush()
        finally:
            self.port.close()
            self.port = None


class VideoSource:
    def __init__(self, source):
        self.source = str(source)
        self.camera = self.open()
        if not self.camera.isOpened():
            hint = "" if self.is_webcam else " (already connected to the ShiftGuard-CAM WiFi? Is the stream not open in another app?)"
            sys.exit(f"Cannot open the camera: {self.source}{hint}")

    @property
    def is_webcam(self):
        return self.source.isdigit()

    def open(self):
        if self.is_webcam:
            return cv2.VideoCapture(int(self.source), cv2.CAP_DSHOW)
        return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS])

    def reopen(self):
        self.camera.release()
        self.camera = self.open()
        return self.camera.isOpened()

    def read(self):
        ok, frame = self.camera.read()
        if ok or self.is_webcam:
            return frame if ok else None
        for attempt in range(1, RECONNECT_TRIES + 1):
            print(f"Stream lost, reconnecting ({attempt}/{RECONNECT_TRIES})...")
            self.camera.release()
            time.sleep(1)
            self.camera = self.open()
            ok, frame = self.camera.read()
            if ok:
                return frame
        return None

    def release(self):
        self.camera.release()


def put_text(frame, text, y, color=(255, 255, 255), scale=0.6, thickness=1):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
