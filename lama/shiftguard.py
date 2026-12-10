import math
import os
import sys
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import serial

PORT = "COM7"
BAUD = 115200
CAM_URL = "http://192.168.4.1:81/stream"
RECONNECT_TRIES = 5
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

CALIBRATION_S = 3.0
EYE_CLOSED_RATIO = 0.7
EYE_CLOSED_S = 1.5
NOD_DELTA = 0.12
NOD_S = 1.5
YAWN_MAR = 0.6
YAWN_S = 1.5
YAWN_COUNT = 2
YAWN_WINDOW_S = 60.0
DANGER_HOLD_S = 3.0
ENV_TRIGGERS_LELAH = True
HOT_TEMP = 32.0
DARK_LDR = 2800

RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (13, 14, 78, 308)
NOSE, CHIN, EYE_A, EYE_B = 1, 152, 33, 263
LABELS = {"0": ("SAFE", (0, 200, 0)), "1": ("LELAH", (0, 220, 255)), "2": ("BAHAYA", (0, 0, 255))}


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model wajah...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def create_landmarker():
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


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


class Detector:
    def __init__(self):
        self.samples = []
        self.calibration_start = None
        self.base_ear = None
        self.base_pitch = None
        self.eyes = Timer()
        self.nod = Timer()
        self.mouth = Timer()
        self.yawn_counted = False
        self.yawns = deque()
        self.danger_until = 0.0

    def calibrate(self, ear, pitch, now):
        if self.calibration_start is None:
            self.calibration_start = now
        self.samples.append((ear, pitch))
        if now - self.calibration_start >= CALIBRATION_S:
            ears = sorted(s[0] for s in self.samples)
            pitches = sorted(s[1] for s in self.samples)
            self.base_ear = ears[len(ears) // 2]
            self.base_pitch = pitches[len(pitches) // 2]

    def update(self, metrics, now):
        if metrics is None:
            self.eyes.update(False, now)
            self.nod.update(False, now)
            self.mouth.update(False, now)
            return
        ear, mar, pitch = metrics
        if self.base_ear is None:
            self.calibrate(ear, pitch, now)
            return
        closed = self.eyes.update(ear < self.base_ear * EYE_CLOSED_RATIO, now)
        nodding = self.nod.update(pitch > self.base_pitch + NOD_DELTA, now)
        if closed >= EYE_CLOSED_S or nodding >= NOD_S:
            self.danger_until = now + DANGER_HOLD_S
        if self.mouth.update(mar > YAWN_MAR, now) >= YAWN_S:
            if not self.yawn_counted:
                self.yawns.append(now)
                self.yawn_counted = True
        elif mar <= YAWN_MAR:
            self.yawn_counted = False

    def state(self, env, now):
        while self.yawns and now - self.yawns[0] > YAWN_WINDOW_S:
            self.yawns.popleft()
        if now < self.danger_until:
            return "2"
        hot = env.get("TEMP", 0) >= HOT_TEMP
        dark = env.get("LDR", 0) >= DARK_LDR
        if len(self.yawns) >= YAWN_COUNT or (ENV_TRIGGERS_LELAH and (hot or dark)):
            return "1"
        return "0"


def read_env(port, env):
    while port.in_waiting:
        line = port.readline().decode(errors="ignore").strip()
        if not line.startswith("TEMP:"):
            continue
        try:
            for part in line.split(","):
                key, value = part.split(":")
                env[key] = float(value)
        except ValueError:
            pass


def draw(frame, state, detector, env):
    label, color = LABELS[state]
    if detector.base_ear is None:
        label, color = "KALIBRASI: tatap kamera", (255, 255, 255)
    cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    info = f"Suhu {env.get('TEMP', 0):.1f}  LDR {env.get('LDR', 0):.0f}  Menguap {len(detector.yawns)}"
    cv2.putText(frame, info, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def open_camera(source):
    if source.isdigit():
        return cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    return cv2.VideoCapture(source, cv2.CAP_FFMPEG)


def read_frame(camera, source):
    ok, frame = camera.read()
    if ok or source.isdigit():
        return camera, ok, frame
    for _ in range(RECONNECT_TRIES):
        camera.release()
        time.sleep(1)
        camera = open_camera(source)
        ok, frame = camera.read()
        if ok:
            return camera, ok, frame
    return camera, False, None


def run(port, camera, source):
    detector = Detector()
    env = {}
    sent = None
    with create_landmarker() as landmarker:
        while True:
            camera, ok, frame = read_frame(camera, source)
            if not ok:
                break
            now = time.monotonic()
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(now * 1000))
            height, width = frame.shape[:2]
            metrics = None
            if result.face_landmarks:
                metrics = face_metrics(result.face_landmarks[0], width, height)
            detector.update(metrics, now)
            read_env(port, env)
            state = detector.state(env, now)
            if state != sent:
                port.write(state.encode())
                sent = state
            draw(frame, state, detector, env)
            cv2.imshow("ShiftGuard", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    return camera


def main():
    ensure_model()
    port = serial.Serial(PORT, BAUD, timeout=0.2)
    camera = None
    try:
        time.sleep(2)
        source = sys.argv[1] if len(sys.argv) > 1 else CAM_URL
        camera = open_camera(source)
        if not camera.isOpened():
            raise SystemExit(f"Kamera tidak bisa dibuka: {source}")
        camera = run(port, camera, source)
    finally:
        port.write(b"0")
        port.flush()
        port.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
