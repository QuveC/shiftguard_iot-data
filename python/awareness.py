DEFAULTS = {
    "hold_s": 3.0,
    "open_ratio": 0.8,
    "max_pitch_up": 0.08,
    "blink_s": 0.5,
    "face_gap_s": 0.5,
    "grace_s": 10.0,
    "passed_show_s": 3.0,
}
INSTRUCTION = "Open your eyes and look at the camera for 3 seconds to turn off the alarm"


def rules_from(cfg):
    return {**DEFAULTS, **(cfg or {})}


class GazeTest:
    def __init__(self, base_ear, base_pitch, rules=None):
        self.rules = rules_from(rules)
        self.base_ear = base_ear
        self.base_pitch = base_pitch
        self.ear_rel = None
        self.pitch_rel = None
        self.reset()

    def reset(self):
        self.held = 0.0
        self.last = None
        self.good = False
        self.gap_since = None
        self.passed = False
        self.reason = None
        self.resets = 0

    def restart(self, reason):
        if self.held > 0:
            self.resets += 1
        self.held = 0.0
        self.good = False
        self.gap_since = None
        self.reason = reason

    def measure(self, metrics):
        if metrics is None:
            self.ear_rel = self.pitch_rel = None
        else:
            self.ear_rel = metrics[0] / self.base_ear
            self.pitch_rel = metrics[2] - self.base_pitch

    def update(self, now, metrics):
        rules = self.rules
        self.measure(metrics)
        if self.passed:
            return False
        dt = 0.0 if self.last is None else now - self.last
        self.last = now
        if dt > rules["face_gap_s"] and self.held > 0:
            self.restart("Camera image interrupted")
        if metrics is not None and self.pitch_rel > rules["max_pitch_up"]:
            self.restart("Head drooping, look straight at the camera")
            return False
        problem = "wajah" if metrics is None else "mata" if self.ear_rel <= rules["open_ratio"] else None
        if problem is None:
            if self.good:
                self.held += dt
            self.good, self.gap_since = True, None
            if self.held >= rules["hold_s"]:
                self.passed = True
                return True
            return False
        self.good = False
        if self.gap_since is None:
            self.gap_since = now
        limit = rules["face_gap_s"] if problem == "wajah" else rules["blink_s"]
        if now - self.gap_since > limit:
            self.restart("Face not visible" if problem == "wajah" else "Eyes closed too long")
        return False

    @property
    def progress(self):
        return min(1.0, self.held / self.rules["hold_s"])

    def status(self):
        return {
            "held_s": round(min(self.held, self.rules["hold_s"]), 2),
            "hold_s": self.rules["hold_s"],
            "progress": round(self.progress, 3),
            "reason": self.reason,
            "resets": self.resets,
            "passed": self.passed,
        }
