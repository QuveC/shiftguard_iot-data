import pytest

import engine
from common import SerialLink
from fakes import BASE_EAR, BASE_PITCH, Clock, Estimator, Port, Source, Tracker, frames
from features import FEATURES
from predictor import Predictor
from profiles import Profiles
from storage import Store

CLOSED = BASE_EAR * 0.5


def serve(cfg, port, stream, baseline=True, user="A", explainer=None, fps=10):
    profiles = Profiles(cfg["storage"]["profiles"])
    if not profiles.exists(user):
        profiles.create(user)
    if baseline:
        profiles.set_baseline(user, BASE_EAR, BASE_PITCH)
    actuator = engine.Actuator(SerialLink(port))
    store = Store(cfg["storage"]["database"])
    session_id = engine.serve(
        Predictor(Estimator(), FEATURES, "uji"), store, profiles, actuator, Source(stream), Tracker(), cfg, user,
        clock=Clock(1 / fps), pause=lambda seconds: None, explainer=explainer,
    )
    return session_id, profiles


def response_time(cfg, session_id):
    store = Store(cfg["storage"]["database"])
    events = store.events(session_id)
    store.close()
    return [float(value) for value in events.loc[events["type"] == "uji_lulus", "detail"]]


def command(cfg, kind, payload):
    def add():
        store = Store(cfg["storage"]["database"])
        store.add_command(kind, payload)
        store.close()
    return add


def commands(cfg):
    store = Store(cfg["storage"]["database"])
    result = store.query("SELECT type, status FROM commands ORDER BY id")
    store.close()
    return result


def read(cfg, session_id):
    store = Store(cfg["storage"]["database"])
    result = store.session(session_id), store.windows(session_id), store.events(session_id)["type"].tolist()
    store.close()
    return result


def test_bahaya_sent_once_and_zero_on_ctrl_c(cfg):
    port = Port()
    session_id, _ = serve(cfg, port, frames(6) + frames(6, ear=CLOSED))
    session, windows, events = read(cfg, session_id)
    assert port.writes == [b"0", b"2", b"0"]
    assert port.closed
    assert session["ended_at"] is not None
    assert events[0] == "mulai_sesi" and "masuk_bahaya" in events and events[-1] == "selesai_sesi"
    assert windows["state"].iloc[-1] == 2


def test_error_mid_session_is_logged_and_monitoring_continues(cfg):
    port = Port()
    session_id, _ = serve(cfg, port, frames(4) + frames(5, ear=CLOSED) + [RuntimeError("rusak")] + frames(3))
    _, windows, events = read(cfg, session_id)
    assert "galat" in events and events.index("galat") < len(events) - 1
    assert port.writes[-1] == b"0" and b"2" in port.writes
    store = Store(cfg["storage"]["database"])
    detail = store.events(session_id).set_index("type").loc["galat", "detail"]
    assert store.sessions()["ended_at"].notna().all() and len(store.sessions()) == 1
    store.close()
    assert detail == "reading the camera: RuntimeError: rusak" and len(windows) >= 9


def test_windows_slide_every_second(cfg):
    session_id, _ = serve(cfg, Port(), frames(10))
    _, windows, _ = read(cfg, session_id)
    assert 7 <= len(windows) <= 8
    assert set(windows["state"]) == {0}


def test_serial_unplugged_is_logged_and_engine_continues(cfg):
    port = Port(fail_after=1)
    session_id, _ = serve(cfg, port, frames(5) + frames(5, ear=CLOSED) + frames(3))
    _, windows, events = read(cfg, session_id)
    assert port.writes == [b"0"]
    assert "serial_putus" in events
    assert len(windows) >= 9


def test_env_values_from_serial(cfg):
    port = Port(["TEMP:27.5,HUM:61.0,LDR:2950"])
    session_id, _ = serve(cfg, port, frames(5))
    _, windows, _ = read(cfg, session_id)
    assert windows["temp"].iloc[-1] == 27.5 and windows["ldr"].iloc[-1] == 2950


def test_face_lost_event_and_no_prediction_without_face(cfg):
    session_id, _ = serve(cfg, Port(), frames(4) + frames(7, face=False) + frames(2))
    _, windows, events = read(cfg, session_id)
    assert events.count("wajah_hilang") == 1
    faceless = windows[windows["face_ratio"] < 0.5]
    assert not faceless.empty and faceless["p_safe"].isna().all() and faceless["pred"].isna().all()


def test_short_frame_gap_is_not_camera_loss(cfg):
    session_id, _ = serve(cfg, Port(), frames(4) + ["putus"] * 20 + frames(4))
    _, _, events = read(cfg, session_id)
    assert "kamera_putus" not in events


def test_camera_lost_and_reconnected(cfg):
    session_id, _ = serve(cfg, Port(), frames(4) + ["putus"] * 40 + frames(4))
    _, _, events = read(cfg, session_id)
    assert events.index("kamera_putus") < events.index("kamera_tersambung")


def test_calibrates_and_saves_baseline_when_missing(cfg):
    session_id, profiles = serve(cfg, Port(), frames(8, ear=0.32), baseline=False)
    assert profiles.load("A")["baseline"]["ear"] == pytest.approx(0.32)
    assert read(cfg, session_id)[0] is not None


def test_saved_baseline_is_reused(cfg):
    session_id, _ = serve(cfg, Port(), frames(5))
    store = Store(cfg["storage"]["database"])
    detail = store.events(session_id).iloc[0]["detail"]
    store.close()
    assert "EAR 0.300" in detail


def test_ensure_profile_needs_consent(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    with pytest.raises(SystemExit):
        engine.ensure_profile(profiles, "Budi", False, ask=lambda prompt: "n")
    assert not profiles.exists("Budi")
    engine.ensure_profile(profiles, "Budi", False, ask=lambda prompt: "y")
    assert profiles.exists("Budi")
    with pytest.raises(SystemExit):
        engine.ensure_profile(profiles, "../x", True)


def test_ensure_profile_refuses_simulated_user(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("Demo", simulated=True)
    with pytest.raises(SystemExit):
        engine.ensure_profile(profiles, "Demo", True)


@pytest.mark.parametrize("fps", [5, 10, 15])
def test_bahaya_held_until_eyes_open_and_gaze_three_seconds(cfg, explainer, fps):
    port = Port()
    stream = frames(5, fps=fps) + frames(5, ear=CLOSED, fps=fps) + frames(9, fps=fps)
    session_id, _ = serve(cfg, port, stream, explainer=explainer, fps=fps)
    _, windows, events = read(cfg, session_id)
    assert events.count("masuk_bahaya") == 1 and events.index("masuk_bahaya") < events.index("uji_lulus")
    assert port.writes[:2] == [b"0", b"2"] and port.writes[2] in (b"0", b"1") and port.writes[-1] == b"0"
    [response] = response_time(cfg, session_id)
    assert 3.0 <= response < 6.5
    first = windows.index[windows["state"] == 2][0]
    assert (windows.loc[first:first + 2, "state"] == 2).all()
    assert windows["state"].iloc[-1] == 0


@pytest.mark.parametrize("fps", [5, 10, 15])
def test_gaze_test_resets_on_long_closure_head_down_and_face_loss(cfg, fps):
    port = Port()
    stream = (frames(5, fps=fps) + frames(5, ear=CLOSED, fps=fps)
              + frames(2, fps=fps) + frames(1, ear=CLOSED, fps=fps)
              + frames(2, fps=fps) + frames(0.6, pitch=BASE_PITCH + 0.15, fps=fps)
              + frames(2, fps=fps) + frames(1, face=False, fps=fps) + frames(2, fps=fps))
    session_id, _ = serve(cfg, port, stream, fps=fps)
    _, windows, events = read(cfg, session_id)
    assert "uji_lulus" not in events
    assert windows["state"].iloc[-1] == 2 and port.writes == [b"0", b"2", b"0"]


@pytest.mark.parametrize("fps", [5, 10, 15])
def test_short_blinks_and_brief_face_loss_still_pass(cfg, fps):
    port = Port()
    stream = (frames(5, fps=fps) + frames(5, ear=CLOSED, fps=fps) + frames(1.2, fps=fps) + frames(0.2, ear=CLOSED, fps=fps)
              + frames(1.0, fps=fps) + frames(0.4, face=False, fps=fps) + frames(2.5, fps=fps))
    session_id, _ = serve(cfg, port, stream, fps=fps)
    assert len(response_time(cfg, session_id)) == 1


@pytest.mark.parametrize("fps", [5, 10, 15])
def test_bahaya_returns_after_grace_only_with_new_eye_closure(cfg, fps):
    port = Port()
    stream = (frames(5, fps=fps) + frames(5, ear=CLOSED, fps=fps) + frames(3.5, fps=fps)
              + frames(13, fps=fps) + frames(5, ear=CLOSED, fps=fps) + frames(1, fps=fps))
    session_id, _ = serve(cfg, port, stream, fps=fps)
    _, windows, events = read(cfg, session_id)
    assert events.count("masuk_bahaya") == 2 and events.count("uji_lulus") == 1
    assert port.writes.count(b"2") == 2 and port.writes[-1] == b"0"


def test_new_closure_inside_grace_can_trigger_bahaya_again(cfg):
    port = Port()
    stream = frames(5) + frames(5, ear=CLOSED) + frames(3.5) + frames(2) + frames(4, ear=CLOSED) + frames(1)
    session_id, _ = serve(cfg, port, stream)
    _, _, events = read(cfg, session_id)
    assert events.count("masuk_bahaya") == 2


def test_engine_state_reports_gaze_progress(cfg):
    seen = []

    def snapshot():
        store = Store(cfg["storage"]["database"])
        seen.append(store.engine_state()["detail"]["ack"])
        store.close()

    stream = frames(5) + frames(5, ear=CLOSED) + frames(1.6) + [snapshot] + frames(1.6) + [snapshot] + frames(1)
    serve(cfg, Port(), stream)
    assert seen[0]["active"] and 1.0 <= seen[0]["held_s"] <= 1.6 and seen[0]["hold_s"] == 3.0
    assert seen[1]["passed"] and not seen[1]["active"] and seen[1]["progress"] == 1.0


def test_reason_saved_with_bahaya_event(cfg, explainer):
    session_id, _ = serve(cfg, Port(), frames(5) + frames(5, ear=CLOSED), explainer=explainer)
    store = Store(cfg["storage"]["database"])
    detail = store.events(session_id).set_index("type").loc["masuk_bahaya", "detail"]
    windows = store.windows(session_id)
    store.close()
    assert "DANGER probability 80%" in detail and "PERCLOS" in detail
    assert windows.loc[windows["state"] > 0, "reason"].notna().all()
    assert windows.loc[windows["state"] == 0, "reason"].isna().all()


def test_emergency_button_releases_alarm(cfg):
    port = Port()
    stream = frames(5) + frames(5, ear=CLOSED) + frames(2) + [command(cfg, "alarm_off", {})] + frames(7)
    session_id, _ = serve(cfg, port, stream)
    _, windows, events = read(cfg, session_id)
    assert "alarm_darurat" in events and "uji_lulus" not in events
    assert commands(cfg).iloc[-1]["status"] == "selesai"
    assert port.writes[:2] == [b"0", b"2"] and port.writes[2] in (b"0", b"1")
    assert windows["state"].iloc[-1] == 0


def test_old_commands_are_expired_at_start(cfg):
    command(cfg, "alarm_off", {})()
    serve(cfg, Port(), frames(5) + frames(5, ear=CLOSED) + frames(3))
    assert commands(cfg).iloc[0]["status"] == "kedaluwarsa"


def test_readiness_check_runs_60_seconds_with_profile_baseline(cfg):
    Profiles(cfg["storage"]["profiles"]).create("Budi")
    Profiles(cfg["storage"]["profiles"]).set_baseline("Budi", BASE_EAR, BASE_PITCH)
    stream = frames(4) + [command(cfg, "readiness", {"user": "Budi"})] + frames(64)
    session_id, _ = serve(cfg, Port(), stream)
    store = Store(cfg["storage"]["database"])
    result = store.readiness("Budi")
    events = store.events(session_id)
    store.close()
    assert commands(cfg).iloc[-1]["status"] == "selesai"
    assert len(result) == 1 and result.iloc[0]["verdict"] == "Siap" and result.iloc[0]["safe_pct"] == 100.0
    assert events["detail"].str.contains("Budi: Ready").any()


def test_readiness_check_with_eyes_closing_advises_rest(cfg):
    stream = frames(4) + [command(cfg, "readiness", {"user": "A"})] + frames(30) + frames(5, ear=CLOSED) + frames(30)
    serve(cfg, Port(), stream)
    store = Store(cfg["storage"]["database"])
    result = store.readiness("A").iloc[0]
    store.close()
    assert result["verdict"] == "Sebaiknya istirahat dulu" and result["bahaya_pct"] > 0


def test_readiness_check_refused_without_baseline(cfg):
    Profiles(cfg["storage"]["profiles"]).create("Citra")
    serve(cfg, Port(), frames(3) + [command(cfg, "readiness", {"user": "Citra"})] + frames(3))
    assert commands(cfg).iloc[-1]["status"].startswith("ditolak: profile Citra has no baseline")


def test_readiness_check_fails_when_face_hidden(cfg):
    stream = frames(4) + [command(cfg, "readiness", {"user": "A"})] + frames(64, face=False)
    serve(cfg, Port(), stream)
    assert commands(cfg).iloc[-1]["status"].startswith("gagal")


class RecordingView:
    def __init__(self):
        self.views = []

    def face_box(self):
        return None

    def brightness(self, frame):
        return None

    def show(self, frame, view, now):
        self.views.append(view)
        return False

    def offline(self, now):
        pass

    def close(self):
        pass


def test_overlay_shows_gaze_instruction_progress_and_debug_values(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", BASE_EAR, BASE_PITCH)
    view = RecordingView()
    store = Store(cfg["storage"]["database"])
    stream = frames(5) + frames(5, ear=CLOSED) + frames(6)
    engine.serve(Predictor(Estimator(), FEATURES, "uji"), store, profiles, engine.Actuator(SerialLink(Port())), Source(stream),
                 Tracker(), cfg, "A", view=view, clock=Clock(), pause=lambda seconds: None, debug_ack=True)
    alarm = [v for v in view.views if v.get("big") and v["big"][0] == "Open your eyes and look at the camera"]
    assert alarm and all(ord(c) < 128 for v in alarm for line in v["big"] + v["lines"] for c in line)
    progress = [v["progress"] for v in alarm]
    assert progress[0] == 0 and max(progress) > 0.9 and progress == sorted(progress)
    assert any(v.get("big") and v["big"][0].startswith("Passed") and v["progress"] == 1.0 for v in view.views)
    debug = [line for line in alarm[-1]["lines"] if line.startswith("DEBUG")]
    assert "EAR rel 1.00 (pass > 0.80)" in debug[0] and "pitch rel +0.000 (max +0.08)" in debug[0]
    assert debug[1].startswith("DEBUG gaze ") and debug[1].endswith("/ 3.0 s  resets 0")


def test_debug_ack_argument():
    assert engine.parse_args(["--debug-ack"]).debug_ack and not engine.parse_args([]).debug_ack
