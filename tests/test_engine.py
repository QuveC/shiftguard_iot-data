import pytest

import engine
from common import SerialLink
from fakes import BASE_EAR, BASE_PITCH, Clock, Estimator, Port, Source, Tracker, frames
from features import FEATURES
from predictor import Predictor
from profiles import Profiles
from storage import Store

CLOSED = BASE_EAR * 0.5


def serve(cfg, port, stream, baseline=True, user="A", explainer=None):
    profiles = Profiles(cfg["storage"]["profiles"])
    if not profiles.exists(user):
        profiles.create(user)
    if baseline:
        profiles.set_baseline(user, BASE_EAR, BASE_PITCH)
    actuator = engine.Actuator(SerialLink(port))
    store = Store(cfg["storage"]["database"])
    session_id = engine.serve(
        Predictor(Estimator(), FEATURES, "uji"), store, profiles, actuator, Source(stream), Tracker(), cfg, user,
        clock=Clock(), pause=lambda seconds: None, explainer=explainer,
    )
    return session_id, profiles


def blinks(count=2):
    return (frames(0.2, ear=CLOSED) + frames(0.4)) * count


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


def test_error_mid_session_still_sends_zero(cfg):
    port = Port()
    with pytest.raises(RuntimeError):
        serve(cfg, port, frames(4) + frames(5, ear=CLOSED) + [RuntimeError("rusak")])
    assert port.writes[-1] == b"0" and b"2" in port.writes
    store = Store(cfg["storage"]["database"])
    assert store.sessions()["ended_at"].notna().all()
    store.close()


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


def test_camera_lost_and_reconnected(cfg):
    session_id, _ = serve(cfg, Port(), frames(4) + ["putus"] * 3 + frames(4))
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


def test_bahaya_held_until_two_fast_blinks(cfg, explainer):
    port = Port()
    stream = frames(5) + frames(5, ear=CLOSED) + frames(4) + blinks() + frames(4)
    session_id, _ = serve(cfg, port, stream, explainer=explainer)
    _, windows, events = read(cfg, session_id)
    assert port.writes == [b"0", b"2", b"0", b"0"]
    assert events.index("masuk_bahaya") < events.index("uji_lulus")
    store = Store(cfg["storage"]["database"])
    detail = store.events(session_id).set_index("type").loc["uji_lulus", "detail"]
    store.close()
    assert 4.0 < float(detail) < 8.0
    held = windows[windows["reason"].str.startswith("Alarm bertahan", na=False)]
    assert not held.empty and (held["state"] == 2).all() and (held["pred"] == 0).all()
    assert windows["state"].iloc[-1] == 0


def test_bahaya_stays_without_awareness_test(cfg):
    port = Port()
    session_id, _ = serve(cfg, port, frames(5) + frames(5, ear=CLOSED) + frames(6) + blinks(1) + frames(3))
    _, windows, events = read(cfg, session_id)
    assert "uji_lulus" not in events
    assert windows["state"].iloc[-1] == 2
    assert port.writes == [b"0", b"2", b"0"]


def test_reason_saved_with_bahaya_event(cfg, explainer):
    session_id, _ = serve(cfg, Port(), frames(5) + frames(5, ear=CLOSED), explainer=explainer)
    store = Store(cfg["storage"]["database"])
    detail = store.events(session_id).set_index("type").loc["masuk_bahaya", "detail"]
    windows = store.windows(session_id)
    store.close()
    assert "probabilitas BAHAYA 80%" in detail and "PERCLOS" in detail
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
    assert events["detail"].str.contains("Budi: Siap").any()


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
    assert commands(cfg).iloc[-1]["status"].startswith("ditolak: profil Citra belum punya baseline")


def test_readiness_check_fails_when_face_hidden(cfg):
    stream = frames(4) + [command(cfg, "readiness", {"user": "A"})] + frames(64, face=False)
    serve(cfg, Port(), stream)
    assert commands(cfg).iloc[-1]["status"].startswith("gagal")
