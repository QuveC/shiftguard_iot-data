import statistics

from common import CALIBRATION_S, EYE_CLOSED_RATIO, WINDOW_S, Calibrator
from features import CALIB_WINDOWS, SessionCalibration, SlidingWindow

INSTRUCTION = "Sit upright, look at the camera lens, eyes normally open"
CHECKS = (
    ("wajah", "Face detected the whole time"),
    ("posisi", "Face centered and large enough"),
    ("kepala", "Head upright"),
    ("cahaya", "Enough light"),
    ("kedip", "No long blink"),
)
DEFAULTS = {
    "countdown_s": 3,
    "max_attempts": 3,
    "min_face_ratio": 0.9,
    "min_centered_ratio": 0.8,
    "center_tolerance": 0.2,
    "min_face_width": 0.18,
    "pitch_range": [0.2, 0.55],
    "max_pitch_std": 0.05,
    "min_brightness": 45,
    "max_closure_s": 1.0,
    "max_face_gap_s": 3.0,
}
PHASES = ("persiapan", "baseline", "patokan", "selesai", "gagal")


def placed(box, rules):
    if box is None:
        return None
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tolerance = rules["center_tolerance"]
    return abs(cx - 0.5) <= tolerance and abs(cy - 0.5) <= tolerance + 0.05 and x1 - x0 >= rules["min_face_width"]


def place_hint(box, rules):
    x0, y0, x1, y1 = box
    if x1 - x0 < rules["min_face_width"]:
        return "move closer to the camera"
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if abs(cx - 0.5) > rules["center_tolerance"]:
        return "move to the center of the screen"
    return "raise or lower the camera so your face is centered"


class Quality:
    def __init__(self, rules, dark_ldr=None):
        self.rules = rules
        self.dark_ldr = dark_ldr
        self.frames = 0
        self.faces = 0
        self.boxes = 0
        self.centered = 0
        self.pitches = []
        self.brightness = []
        self.ldr = None
        self.ears = []
        self.last_box = None
        self.last_face = None
        self.gap_start = None
        self.longest_gap = 0.0

    def add(self, now, metrics, box=None, brightness=None, ldr=None):
        self.frames += 1
        if metrics is not None:
            self.faces += 1
            self.ears.append((now, metrics[0]))
            self.pitches.append(metrics[2])
            self.last_face = now
            self.gap_start = None
        else:
            self.gap_start = now if self.gap_start is None else self.gap_start
            self.longest_gap = max(self.longest_gap, now - self.gap_start)
        self.last_box = box
        ok = placed(box, self.rules)
        if ok is not None:
            self.boxes += 1
            self.centered += int(ok)
        if brightness is not None:
            self.brightness.append(brightness)
        if ldr is not None:
            self.ldr = ldr

    def longest_closure(self, base_ear):
        if base_ear is None or not self.ears:
            return 0.0
        longest, start = 0.0, None
        for t, ear in self.ears:
            if ear < EYE_CLOSED_RATIO * base_ear:
                start = t if start is None else start
                longest = max(longest, t - start)
            else:
                start = None
        return longest

    def items(self, base_ear=None):
        rules = self.rules
        result = {}
        if self.frames == 0:
            return {key: ("na", "Not assessed yet") for key, _ in CHECKS}
        ratio = self.faces / self.frames
        result["wajah"] = (("ok", f"Face visible {ratio:.0%} of the time") if ratio >= rules["min_face_ratio"]
                           else ("fail", f"Face only visible {ratio:.0%} of the time, keep facing the camera"))
        if self.boxes == 0:
            result["posisi"] = ("na", "Not assessed")
        else:
            share = self.centered / self.boxes
            hint = place_hint(self.last_box, rules) if self.last_box is not None and not placed(self.last_box, rules) else "move to the center of the screen"
            result["posisi"] = (("ok", f"Face centered {share:.0%} of the time") if share >= rules["min_centered_ratio"]
                                else ("fail", f"Face not centered or too small, {hint}"))
        if not self.pitches:
            result["kepala"] = ("na", "No face yet")
        else:
            low, high = rules["pitch_range"]
            middle = statistics.median(self.pitches)
            spread = statistics.pstdev(self.pitches)
            if not low <= middle <= high:
                result["kepala"] = ("fail", "Head not upright, look straight at the camera lens")
            elif spread > rules["max_pitch_std"]:
                result["kepala"] = ("fail", "Head moving too much, hold an upright position")
            else:
                result["kepala"] = ("ok", "Head upright and steady")
        dark_room = self.ldr is not None and self.dark_ldr is not None and self.ldr >= self.dark_ldr
        if self.brightness and statistics.median(self.brightness) < rules["min_brightness"]:
            result["cahaya"] = ("fail", "Image too dark, turn on a light or face the light")
        elif dark_room:
            result["cahaya"] = ("warn", f"Room is dark according to the LDR ({self.ldr:.0f}), face still visible")
        elif self.brightness or self.ldr is not None:
            result["cahaya"] = ("ok", "Enough light")
        else:
            result["cahaya"] = ("na", "Not assessed")
        if base_ear is None:
            result["kedip"] = ("na", "Assessed after the eye measurement")
        else:
            longest = self.longest_closure(base_ear)
            result["kedip"] = (("ok", "No long blink") if longest <= rules["max_closure_s"]
                               else ("fail", f"Eyes closed {longest:.1f} s, keep your eyes normally open"))
        return result

    def failure(self, base_ear=None):
        for key, (status, message) in self.items(base_ear).items():
            if status == "fail":
                return message
        return None

    def report(self, base_ear=None):
        items = self.items(base_ear)
        return [{"kunci": key, "nama": name, "status": items[key][0], "teks": items[key][1]} for key, name in CHECKS]


class CalibrationRun:
    def __init__(self, rules=None, needs_dkal=False, step_s=1.0, dark_ldr=None):
        self.rules = {**DEFAULTS, **(rules or {})}
        self.needs_dkal = needs_dkal
        self.step_s = step_s
        self.dark_ldr = dark_ldr
        self.attempt = 1
        self.reason = None
        self.result = None
        self.now = None
        self.reset(None)

    def reset(self, now):
        self.phase = "persiapan"
        self.phase_start = now
        self.quality = Quality(self.rules, self.dark_ldr)
        self.calibrator = Calibrator()
        self.window = None
        self.session = None
        self.waiting = None

    @property
    def done(self):
        return self.phase == "selesai"

    @property
    def failed(self):
        return self.phase == "gagal"

    @property
    def finished(self):
        return self.done or self.failed

    @property
    def total_s(self):
        return self.rules["countdown_s"] + CALIBRATION_S + (CALIB_WINDOWS * WINDOW_S if self.needs_dkal else 0.0)

    def begin(self, phase, now):
        self.phase = phase
        self.phase_start = now
        self.quality = Quality(self.rules, self.dark_ldr)

    def retry(self, now, reason):
        self.reason = reason
        self.attempt += 1
        if self.attempt > self.rules["max_attempts"]:
            self.phase = "gagal"
            return
        self.reset(now)

    def add(self, now, metrics, box=None, brightness=None, ldr=None):
        self.now = now
        if self.finished:
            return self.phase
        if self.phase_start is None:
            self.phase_start = now
        self.quality.add(now, metrics, box, brightness, ldr)
        getattr(self, f"step_{self.phase}")(now, metrics, box)
        return self.phase

    def step_persiapan(self, now, metrics, box):
        if metrics is None:
            self.waiting = "Face not visible to the camera yet"
        elif placed(box, self.rules) is False:
            self.waiting = f"Position your face: {place_hint(box, self.rules)}"
        else:
            self.waiting = None
        if self.waiting is not None:
            self.phase_start = now
            self.quality = Quality(self.rules, self.dark_ldr)
            return
        if now - self.phase_start >= self.rules["countdown_s"]:
            self.begin("baseline", now)

    def step_baseline(self, now, metrics, box):
        if metrics is not None:
            self.calibrator.add(metrics[0], metrics[2], now)
        if self.quality.longest_gap > self.rules["max_face_gap_s"]:
            self.retry(now, "Face lost from the camera while measuring the eyes")
            return
        if not self.calibrator.done:
            if now - self.phase_start > CALIBRATION_S + self.rules["max_face_gap_s"]:
                self.retry(now, "Face not visible long enough to measure the eyes")
            return
        failure = self.quality.failure(self.calibrator.base_ear)
        if failure:
            self.retry(now, failure)
        elif self.needs_dkal:
            self.begin("patokan", now)
            self.window = SlidingWindow(self.calibrator.base_ear, self.calibrator.base_pitch, self.step_s)
            self.session = SessionCalibration()
        else:
            self.finish()

    def step_patokan(self, now, metrics, box):
        if self.quality.longest_gap > self.rules["max_face_gap_s"]:
            self.retry(now, "Face lost from the camera for more than a few seconds")
            return
        for features in self.window.add(now, metrics):
            if features["longest_closure_s"] > self.rules["max_closure_s"]:
                self.retry(now, f"Eyes closed {features['longest_closure_s']:.1f} s, keep your eyes normally open")
                return
            self.session.add(now, features)
        if self.session.done:
            failure = self.quality.failure(self.calibrator.base_ear)
            if failure:
                self.retry(now, failure)
            else:
                self.finish()
        elif now - self.phase_start > 2 * CALIB_WINDOWS * WINDOW_S + 10:
            self.retry(now, "Too many windows without a face, try again while looking at the camera")

    def finish(self):
        self.phase = "selesai"
        self.result = {
            "ear": float(self.calibrator.base_ear),
            "pitch": float(self.calibrator.base_pitch),
            "dkal": None if self.session is None else dict(self.session.baseline),
        }

    def elapsed(self):
        if self.now is None or self.phase_start is None:
            return 0.0
        countdown = self.rules["countdown_s"]
        if self.phase == "persiapan":
            return min(countdown, self.now - self.phase_start)
        if self.phase == "baseline":
            return countdown + min(CALIBRATION_S, self.now - self.phase_start)
        if self.phase == "patokan":
            return countdown + CALIBRATION_S + len(self.session.rows) * WINDOW_S
        return self.total_s

    def message(self):
        if self.phase == "persiapan":
            return self.waiting or "Get ready, measuring starts soon"
        if self.phase == "baseline":
            return "Measuring eye openness and head position, hold still"
        if self.phase == "patokan":
            return f"Measuring your normal eye pattern ({len(self.session.rows)}/{CALIB_WINDOWS} windows)"
        if self.phase == "selesai":
            return "Calibration succeeded"
        return f"Calibration failed: {self.reason}"

    def status(self):
        countdown = None
        if self.phase == "persiapan" and self.waiting is None and self.now is not None and self.phase_start is not None:
            countdown = max(1, int(self.rules["countdown_s"] - (self.now - self.phase_start) + 0.999))
        elapsed = self.elapsed()
        return {
            "phase": self.phase,
            "attempt": min(self.attempt, self.rules["max_attempts"]),
            "max_attempts": self.rules["max_attempts"],
            "reason": self.reason,
            "instruction": INSTRUCTION,
            "message": self.message(),
            "countdown": countdown,
            "progress": round(min(1.0, elapsed / self.total_s), 3),
            "remaining_s": round(max(0.0, self.total_s - elapsed), 1),
            "checks": self.quality.report(self.calibrator.base_ear),
            "result": self.result,
        }
