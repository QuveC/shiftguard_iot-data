import numpy as np
import pytest

import engine
from common import SerialLink
from fakes import BASE_EAR, BASE_PITCH, CalibratedEstimator, Clock, Estimator, Port, Source, Tracker, frames
from features import FEATURE_SETS, FEATURES
from predictor import Predictor
from profiles import Profiles
from storage import Store

CLOSED = BASE_EAR * 0.5


def command(cfg, kind, payload=None):
    def add():
        store = Store(cfg["storage"]["database"])
        store.add_command(kind, payload or {})
        store.close()
    return add


def snapshot(cfg, seen):
    def take():
        store = Store(cfg["storage"]["database"])
        state = store.engine_state()
        store.close()
        seen.append(state)
    return take


def start(cfg, stream, user=None, predictor=None, port=None):
    profiles = Profiles(cfg["storage"]["profiles"])
    store = Store(cfg["storage"]["database"])
    port = port or Port()
    session_id = engine.serve(
        predictor or Predictor(Estimator(), FEATURES, "uji"), store, profiles, engine.Actuator(SerialLink(port)),
        Source(stream), Tracker(), cfg, user, clock=Clock(), pause=lambda seconds: None, stream_url="http://127.0.0.1:8765/stream",
    )
    return session_id, profiles, port


def statuses(cfg):
    store = Store(cfg["storage"]["database"])
    result = store.query("SELECT type, status FROM commands ORDER BY id")
    store.close()
    return list(zip(result["type"], result["status"]))


def test_engine_waits_in_siaga_with_actuator_zero_and_no_session(cfg):
    seen = []
    session_id, _, port = start(cfg, frames(3) + [snapshot(cfg, seen)] + frames(2))
    store = Store(cfg["storage"]["database"])
    assert store.sessions().empty and session_id is None
    final = store.engine_state()
    store.close()
    assert seen[0]["mode"] == "SIAGA" and seen[0]["session_id"] is None and seen[0]["camera"] == 1
    assert seen[0]["model_version"] == "uji" and seen[0]["stream_url"].startswith("http://127.0.0.1")
    assert final["mode"] == "MATI"
    assert set(port.writes) <= {b"0"}


def test_full_flow_from_dashboard_commands(cfg):
    Profiles(cfg["storage"]["profiles"]).create("Budi")
    seen = []
    stream = (
        frames(2) + [command(cfg, "select_user", {"user": "Budi"})] + frames(2) + [snapshot(cfg, seen)]
        + [command(cfg, "calibrate", {"user": "Budi"})] + frames(2) + [snapshot(cfg, seen)] + frames(8) + [snapshot(cfg, seen)]
        + [command(cfg, "start_session", {"user": "Budi"})] + frames(6) + [snapshot(cfg, seen)]
        + frames(5, ear=CLOSED) + [command(cfg, "alarm_off", {})] + frames(3)
        + [command(cfg, "stop_session")] + frames(3) + [snapshot(cfg, seen)]
    )
    session_id, profiles, port = start(cfg, stream)
    modes = [state["mode"] for state in seen]
    assert modes == ["SIAGA", "KALIBRASI", "SIAGA", "SESI", "SIAGA"]
    assert seen[0]["user"] == "Budi"
    assert seen[1]["detail"]["calibration"]["instruction"].startswith("Sit upright")
    assert seen[2]["detail"]["last_calibration"]["ok"] and seen[2]["detail"]["last_calibration"]["user"] == "Budi"
    assert seen[3]["session_id"] == session_id and seen[4]["session_id"] is None
    assert profiles.load("Budi")["baseline"]["ear"] == pytest.approx(BASE_EAR)
    assert [kind for kind, status in statuses(cfg) if status not in ("selesai",)] == []
    store = Store(cfg["storage"]["database"])
    session = store.session(session_id)
    events = store.events(session_id)["type"].tolist()
    store.close()
    assert session["ended_at"] is not None and "alarm_darurat" in events and events[-1] == "selesai_sesi"
    assert port.writes[-2:] == [b"0", b"0"] and b"2" in port.writes


def test_commands_are_refused_when_engine_is_busy(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    profiles.create("Demo", simulated=True)
    stream = (
        frames(2) + [command(cfg, "start_session", {"user": "Demo"}), command(cfg, "start_session", {"user": "Tidak"}),
                     command(cfg, "alarm_off"), command(cfg, "stop_session"), command(cfg, "terbang")]
        + frames(2) + [command(cfg, "start_session", {"user": "A"})] + frames(2)
        + [command(cfg, "calibrate", {"user": "A"}), command(cfg, "select_user", {"user": "A"}),
           command(cfg, "start_session", {"user": "A"})] + frames(2)
    )
    start(cfg, stream)
    result = statuses(cfg)
    assert result[0][1].startswith("ditolak: Demo is a simulated-data user")
    assert result[1][1].startswith("ditolak: user Tidak does not exist")
    assert result[2][1].startswith("diabaikan") and result[3][1].startswith("diabaikan") and result[4][1].startswith("diabaikan")
    assert result[5] == ("start_session", "selesai")
    assert all(status.startswith("ditolak: a session is running") for _, status in result[6:])


def test_new_user_needs_consent_flag(cfg):
    start(cfg, frames(2) + [command(cfg, "select_user", {"user": "Citra"}), command(cfg, "select_user", {"user": "Dewi", "setuju": True})]
          + frames(2))
    result = statuses(cfg)
    profiles = Profiles(cfg["storage"]["profiles"])
    assert result[0][1].startswith("ditolak") and not profiles.exists("Citra")
    assert result[1][1] == "selesai" and profiles.exists("Dewi")


def test_start_session_refused_without_calibration(cfg):
    Profiles(cfg["storage"]["profiles"]).create("Budi")
    start(cfg, frames(2) + [command(cfg, "start_session", {"user": "Budi"})] + frames(2))
    assert statuses(cfg)[0][1] == "ditolak: profile Budi is not calibrated, open the Calibration page first"


def test_calibration_retries_then_fails_with_reason(cfg):
    Profiles(cfg["storage"]["profiles"]).create("Budi")
    seen = []
    tilted = frames(30, pitch=0.9)
    start(cfg, frames(1) + [command(cfg, "calibrate", {"user": "Budi"})] + tilted + [snapshot(cfg, seen)])
    assert statuses(cfg)[0][1].startswith("gagal: Head not upright")
    assert seen[0]["mode"] == "SIAGA" and not seen[0]["detail"]["last_calibration"]["ok"]
    assert Profiles(cfg["storage"]["profiles"]).load("Budi")["baseline"] is None


def test_calibration_can_be_cancelled(cfg):
    Profiles(cfg["storage"]["profiles"]).create("Budi")
    start(cfg, frames(1) + [command(cfg, "calibrate", {"user": "Budi"})] + frames(2) + [command(cfg, "cancel_calibration")] + frames(2))
    assert statuses(cfg) == [("calibrate", "dibatalkan"), ("cancel_calibration", "selesai")]


def test_readiness_without_session_uses_check_mode(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    seen = []
    start(cfg, frames(2) + [command(cfg, "readiness", {"user": "A"})] + frames(3) + [snapshot(cfg, seen)] + frames(62))
    store = Store(cfg["storage"]["database"])
    result = store.readiness("A")
    store.close()
    assert seen[0]["mode"] == "CEK_KESIAPAN" and seen[0]["detail"]["check"]["user"] == "A"
    assert statuses(cfg)[-1] == ("readiness", "selesai") and result.iloc[0]["verdict"] == "Siap"


def test_calibration_for_calibrated_model_saves_30_second_pattern_and_session_reuses_it(cfg):
    Profiles(cfg["storage"]["profiles"]).create("Budi")
    predictor = Predictor(CalibratedEstimator(), FEATURE_SETS["wajah-terkalibrasi"], "uji")
    stream = frames(1) + [command(cfg, "calibrate", {"user": "Budi"})] + frames(45) + [command(cfg, "start_session", {"user": "Budi"})] + frames(6)
    session_id, profiles, _ = start(cfg, stream, predictor=predictor)
    baseline = profiles.load("Budi")["baseline"]
    store = Store(cfg["storage"]["database"])
    windows = store.windows(session_id)
    events = store.events(session_id)
    store.close()
    assert baseline["dkal"] and set(baseline["dkal"]) >= {"ear_mean", "perclos"}
    assert "30-second reference from the calibration just done" in " ".join(events["detail"].fillna(""))
    assert windows["p_safe"].notna().all()


def test_old_user_argument_still_starts_session(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    session_id, _, _ = start(cfg, frames(5), user="A")
    store = Store(cfg["storage"]["database"])
    assert store.session(session_id)["user"] == "A" and not store.windows(session_id).empty
    store.close()


class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y


def test_view_publishes_overlay_frames_without_touching_disk(tmp_path, monkeypatch):
    from stream import FrameHub

    monkeypatch.chdir(tmp_path)
    hub = FrameHub(width=320, quality=70, fps=10)
    view = engine.View(Tracker(), hub)
    view.capture = type("C", (), {"landmarks": [Point(0.4 + 0.0002 * i, 0.4 + 0.0002 * i) for i in range(478)]})()
    image = np.full((480, 640, 3), 90, np.uint8)
    assert view.brightness(image) == pytest.approx(90, abs=1)
    assert view.face_box() == pytest.approx((0.4, 0.4, 0.4 + 0.0002 * 477, 0.4 + 0.0002 * 477))
    view.show(image, {"title": "BAHAYA", "color": "#EF4444", "lines": ["uji"], "big": ["Kedipkan mata"], "countdown": 3, "progress": 0.5}, 1.0)
    assert hub.jpeg[:2] == b"\xff\xd8" and hub.count == 1
    assert not view.show(image, {"title": "SAFE"}, 1.01) and hub.count == 1
    view.offline(2.0)
    assert hub.count == 2
    assert list(tmp_path.iterdir()) == []
