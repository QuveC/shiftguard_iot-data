import sys
import time
from collections import deque

import cv2

from common import (
    CAM_URL, EYE_CLOSED_RATIO, LABELS, YAWN_MAR, YAWN_S,
    Calibrator, FaceTracker, SerialLink, Timer, VideoSource, require_model,
)

EYE_CLOSED_S = 1.5
NOD_DELTA = 0.12
NOD_S = 1.5
YAWN_COUNT = 2
YAWN_WINDOW_S = 60.0
DANGER_HOLD_S = 3.0
ENV_TRIGGERS_LELAH = True
HOT_TEMP = 32.0
DARK_LDR = 2800


class Detector:
    def __init__(self):
        self.calibration = Calibrator()
        self.eyes = Timer()
        self.nod = Timer()
        self.mouth = Timer()
        self.yawn_counted = False
        self.yawns = deque()
        self.danger_until = 0.0

    @property
    def calibrated(self):
        return self.calibration.done

    def update(self, metrics, now):
        if metrics is None:
            self.eyes.update(False, now)
            self.nod.update(False, now)
            self.mouth.update(False, now)
            return
        ear, mar, pitch = metrics
        if not self.calibrated:
            self.calibration.add(ear, pitch, now)
            return
        base_ear, base_pitch = self.calibration.base_ear, self.calibration.base_pitch
        closed = self.eyes.update(ear < base_ear * EYE_CLOSED_RATIO, now)
        nodding = self.nod.update(pitch > base_pitch + NOD_DELTA, now)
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


def draw(frame, state, detector, env):
    label, color = LABELS[state]
    if not detector.calibrated:
        label, color = "CALIBRATION: look at the camera", (255, 255, 255)
    cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    info = f"Temp {env.get('TEMP', 0):.1f}  LDR {env.get('LDR', 0):.0f}  Yawns {len(detector.yawns)}"
    cv2.putText(frame, info, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def run(link, source, tracker):
    detector = Detector()
    sent = None
    while True:
        frame = source.read()
        if frame is None:
            break
        now = time.monotonic()
        frame, metrics = tracker.process(frame, now)
        detector.update(metrics, now)
        env = link.poll()
        state = detector.state(env, now)
        if state != sent:
            link.send(state)
            sent = state
        draw(frame, state, detector, env)
        cv2.imshow("ShiftGuard", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def main():
    require_model()
    link = SerialLink.open()
    source = tracker = None
    try:
        source = VideoSource(sys.argv[1] if len(sys.argv) > 1 else CAM_URL)
        tracker = FaceTracker()
        run(link, source, tracker)
    finally:
        link.close()
        if tracker is not None:
            tracker.close()
        if source is not None:
            source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
