import numpy as np

BASE_EAR, BASE_PITCH = 0.30, 0.40


class Estimator:
    classes_ = np.array([0, 1, 2])

    def predict_proba(self, frame):
        rows = []
        for perclos in frame["perclos"].fillna(0):
            if perclos > 0.5:
                rows.append([0.05, 0.15, 0.80])
            elif perclos > 0.2:
                rows.append([0.2, 0.7, 0.1])
            else:
                rows.append([0.9, 0.08, 0.02])
        return np.array(rows)


class CalibratedEstimator(Estimator):
    def predict_proba(self, frame):
        return super().predict_proba(frame.rename(columns={"perclos_dkal": "perclos"}))


class Port:
    def __init__(self, lines=(), fail_after=None):
        self.lines = [line.encode() + b"\n" for line in lines]
        self.writes = []
        self.fail_after = fail_after
        self.closed = False

    @property
    def in_waiting(self):
        return len(self.lines)

    def readline(self):
        return self.lines.pop(0)

    def write(self, data):
        if self.fail_after is not None and len(self.writes) >= self.fail_after:
            raise OSError("perangkat dicabut")
        self.writes.append(data)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class Source:
    source = "uji"

    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = False

    def read(self):
        frame = next(self.frames, None)
        while callable(frame):
            frame()
            frame = next(self.frames, None)
        if frame is None:
            raise KeyboardInterrupt
        if isinstance(frame, Exception):
            raise frame
        return None if frame == "putus" else frame

    def release(self):
        self.released = True


class Tracker:
    def process(self, frame, now):
        return frame, frame["metrics"]

    def close(self):
        pass


class Clock:
    def __init__(self, step=0.1):
        self.t = 0.0
        self.step = step

    def __call__(self):
        self.t += self.step
        return self.t


def frames(seconds, ear=BASE_EAR, mar=0.1, pitch=BASE_PITCH, face=True, fps=10):
    return [{"metrics": (ear, mar, pitch) if face else None} for _ in range(int(seconds * fps))]
