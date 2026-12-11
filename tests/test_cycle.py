import threading
import time

import numpy as np

import engine
from common import SerialLink
from fakes import BASE_EAR, BASE_PITCH, Clock, Estimator, Port, Source, frames
from features import FEATURES
from predictor import Predictor
from profiles import Profiles
from storage import Store
from stream import FrameHub

CLOSED = BASE_EAR * 0.5
DOWN = BASE_PITCH + 0.15
IMAGE = np.full((240, 320, 3), 90, np.uint8)


class WatchedSource(Source):
    def __init__(self, frames):
        super().__init__(frames)
        self.reconnects = 0
        self.reads_after_release = 0

    def read(self):
        if self.released:
            self.reads_after_release += 1
        return super().read()

    def reconnect(self):
        self.reconnects += 1


class ImageTracker:
    def __init__(self, fail_at=()):
        self.calls = 0
        self.fail_at = set(fail_at)

    def process(self, frame, now):
        self.calls += 1
        if self.calls in self.fail_at:
            raise ValueError("landmark rusak")
        return IMAGE, frame["metrics"]

    def close(self):
        pass


def cycle():
    return (frames(5, ear=CLOSED) + frames(4, pitch=DOWN) + frames(3.5) + frames(12))


def run_engine(cfg, stream, tracker=None):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    port, hub, source = Port(), FrameHub(width=320, quality=60, fps=30), WatchedSource(stream)
    tracker = tracker or ImageTracker()
    session_id = engine.serve(
        Predictor(Estimator(), FEATURES, "uji"), Store(cfg["storage"]["database"]), profiles, engine.Actuator(SerialLink(port)),
        source, tracker, cfg, "A", view=engine.View(tracker, hub), clock=Clock(), pause=lambda seconds: None,
        stream_url="http://127.0.0.1:8765/stream",
    )
    return session_id, port, hub, source


def read(cfg, session_id):
    store = Store(cfg["storage"]["database"])
    result = store.sessions(), store.windows(session_id), store.events(session_id)
    store.close()
    return result


def test_three_full_cycles_keep_camera_stream_and_session_alive(cfg):
    counts, sessions = [], []

    def checkpoint():
        counts.append(hub_ref[0].count)
        store = Store(cfg["storage"]["database"])
        state = store.engine_state()
        store.close()
        sessions.append((state["mode"], state["session_id"], state["camera"]))

    hub_ref = []
    original = FrameHub.__init__

    def remember(self, *args, **kwargs):
        original(self, *args, **kwargs)
        hub_ref.append(self)

    FrameHub.__init__ = remember
    try:
        stream = frames(5) + (cycle() + [checkpoint]) * 3 + frames(2)
        session_id, port, hub, source = run_engine(cfg, stream)
    finally:
        FrameHub.__init__ = original
    all_sessions, windows, events = read(cfg, session_id)
    kinds = events["type"].tolist()
    assert kinds.count("masuk_bahaya") == 3 and kinds.count("uji_lulus") == 3 and "galat" not in kinds
    assert "kamera_putus" not in kinds and kinds[0] == "mulai_sesi" and kinds[-1] == "selesai_sesi"
    assert port.writes[:-1] == [b"0", b"2", b"0", b"2", b"0", b"2", b"0"] and port.writes[-1] == b"0"
    assert len(all_sessions) == 1 and (windows["session_id"] == session_id).all()
    assert sessions == [("SESI", session_id, 1)] * 3
    assert counts == sorted(counts) and len(set(counts)) == 3 and counts[0] > 0 and hub.count > counts[-1]
    assert source.reads_after_release == 0 and source.released
    passes = events[events["type"] == "uji_lulus"]["detail"].astype(float)
    assert ((passes > 7.0) & (passes < 13.0)).all()
    assert windows["state"].iloc[-1] == 0


def test_watchdog_reconnects_camera_after_three_seconds_without_frames(cfg):
    seen = []

    def snapshot():
        store = Store(cfg["storage"]["database"])
        seen.append(store.engine_state())
        store.close()

    stream = frames(5) + ["putus"] * 45 + [snapshot] + ["putus"] * 5 + frames(5) + [snapshot]
    session_id, port, hub, source = run_engine(cfg, stream)
    all_sessions, windows, events = read(cfg, session_id)
    kinds = events["type"].tolist()
    assert kinds.count("kamera_putus") == 1 and kinds.index("kamera_putus") < kinds.index("kamera_tersambung")
    assert "3 seconds" in events.set_index("type").loc["kamera_putus", "detail"]
    assert source.reconnects >= 1 and source.reads_after_release == 0
    lost, back = seen
    assert lost["camera"] == 0 and lost["detail"]["reconnecting"] and lost["mode"] == "SESI" and lost["session_id"] == session_id
    assert back["camera"] == 1 and not back["detail"]["reconnecting"] and back["session_id"] == session_id
    assert len(all_sessions) == 1 and port.writes == [b"0", b"0"]


def test_exception_in_one_frame_is_logged_and_loop_continues(cfg, capsys):
    tracker = ImageTracker(fail_at={30, 31, 32})
    session_id, port, hub, source = run_engine(cfg, frames(4) + frames(5, ear=CLOSED) + frames(4, pitch=DOWN) + frames(4), tracker)
    _, windows, events = read(cfg, session_id)
    kinds = events["type"].tolist()
    assert kinds.count("galat") == 1 and "uji_lulus" in kinds
    assert events.set_index("type").loc["galat", "detail"] == "processing a frame: ValueError: landmark rusak"
    assert "Monitoring continues" in capsys.readouterr().out
    assert tracker.calls == 170 and len(windows) >= 12


class FakeCamera:
    def __init__(self, frames):
        self.frames = list(frames)
        self.lock = threading.Lock()
        self.reopened = 0
        self.released = False
        self.reads = 0

    def read(self):
        time.sleep(0.005)
        with self.lock:
            self.reads += 1
            return self.frames.pop(0) if self.frames else None

    def reopen(self):
        self.reopened += 1
        with self.lock:
            self.frames.extend(["baru"] * 3)
        return True

    def release(self):
        self.released = True


def test_camera_feed_returns_new_frames_and_none_when_stalled():
    camera = FakeCamera(["a", "b"])
    feed = engine.CameraFeed(camera, wait_s=0.2, retry_s=0.01)
    got = [feed.read() for _ in range(3)]
    feed.release()
    assert [g for g in got if g] in (["a", "b"], ["b"]) and got[-1] is None
    assert camera.released and not feed.thread.is_alive()


def test_camera_feed_reconnect_reopens_without_stopping():
    camera = FakeCamera([])
    feed = engine.CameraFeed(camera, wait_s=0.2, retry_s=0.01)
    assert feed.read() is None
    feed.reconnect()
    frame = None
    for _ in range(10):
        frame = feed.read() or frame
        if frame:
            break
    feed.release()
    assert camera.reopened == 1 and frame == "baru" and feed.reconnects == 1


def test_camera_feed_survives_read_errors():
    class Broken(FakeCamera):
        def read(self):
            self.reads += 1
            if self.reads <= 2:
                raise OSError("stream rusak")
            return super().read()

    camera = Broken(["ok"])
    feed = engine.CameraFeed(camera, wait_s=0.3, retry_s=0.01)
    frame = None
    for _ in range(5):
        frame = feed.read() or frame
        if frame:
            break
    feed.release()
    assert frame == "ok" and camera.reads >= 3
