from collections import deque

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

__all__ = ["ENV_FEATURES", "FACE_FEATURES", "FEATURES", "MIN_FACE_RATIO", "WINDOW_S", "SlidingWindow", "with_env"]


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
