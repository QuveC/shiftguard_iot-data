import os
import random

import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest

import simulator
from helpers import ROOT, make_config, make_explainer, window
from profiles import Profiles
from storage import Store
from storage import now as stamp

ROUTER = "app/Live.py"
PAGES = [
    "views/live.py",
    "views/kalibrasi.py",
    "views/cek_kesiapan.py",
    "views/riwayat.py",
    "views/laporan_sesi.py",
    "views/pola_kantuk.py",
    "views/model.py",
    "views/asisten.py",
    "views/pengaturan.py",
]
STREAM = "http://127.0.0.1:8765/stream"


def write_config(directory):
    config = make_config(directory)
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return config, path


@pytest.fixture(scope="module")
def demo_config(tmp_path_factory):
    config, path = write_config(tmp_path_factory.mktemp("demo"))
    store = Store(config["storage"]["database"])
    explainer = make_explainer()
    simulator.run_history(store, Profiles(config["storage"]["profiles"]), config, "Demo", days=4, seed=2, explainer=explainer)
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, config, minutes=10, rng=random.Random(5), explainer=explainer, user="Demo",
                                  stream_url=STREAM)
    for second in range(scenario.total):
        scenario.step(second)
    store.close()
    return path


@pytest.fixture(scope="module")
def empty_config(tmp_path_factory):
    return write_config(tmp_path_factory.mktemp("empty"))[1]


def fresh(config_path):
    config = yaml.safe_load(open(config_path, encoding="utf-8"))
    store = Store(config["storage"]["database"])
    state = store.engine_state()
    if state is not None:
        store.set_engine_state(state["mode"], **{k: state[k] for k in ("user", "session_id", "camera", "serial", "model_version",
                                                                        "stream_url", "simulated", "detail")})
    store.close()


def render(page, config_path, monkeypatch):
    monkeypatch.setenv("SHIFTGUARD_CONFIG", str(config_path))
    fresh(config_path)
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(os.path.join(ROOT, ROUTER), default_timeout=60)
    if page != PAGES[0]:
        app.switch_page(page)
    app.run()
    return app


def text(app):
    return " ".join(m.value for m in app.markdown)


@pytest.fixture(autouse=True)
def clear_caches():
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_simulated_data(page, demo_config, monkeypatch):
    app = render(page, demo_config, monkeypatch)
    assert not app.exception, [e.message for e in app.exception]
    assert "ShiftGuard" in text(app) or "Shift<span>Guard" in text(app)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_empty_database(page, empty_config, monkeypatch):
    app = render(page, empty_config, monkeypatch)
    assert not app.exception, [e.message for e in app.exception]
    assert not app.dataframe


def test_header_shows_engine_mode_user_and_simulation(demo_config, monkeypatch):
    for page in ("views/live.py", "views/riwayat.py", "views/model.py"):
        html = text(render(page, demo_config, monkeypatch))
        assert "SIMULATION MODE" in html and "User: <b>Demo</b>" in html and "SESSION" in html


def test_header_shows_engine_off_when_no_engine(empty_config, monkeypatch):
    html = text(render("views/live.py", empty_config, monkeypatch))
    assert "ENGINE OFF" in html and "Camera not active" in html and "The engine is not running" in html


def test_live_page_shows_state_video_and_probabilities(demo_config, monkeypatch):
    html = text(render("views/live.py", demo_config, monkeypatch))
    assert f'src="{STREAM}"' in html
    assert any(state in html for state in ("SAFE", "DROWSY", "DANGER")) and "Model probabilities" in html
    assert "PERCLOS" in html and "Temperature" in html and "Humidity" in html and "Light" in html


def session_with(config, store, **extra):
    sid = store.start_session("A", "http://cam", "uji", mode="live")
    store.add_window(sid, window(stamp(), **extra))
    store.beat(sid, camera=True, serial=True)
    store.set_engine_state("SESI", user="A", session_id=sid, camera=True, serial=True, model_version="uji", stream_url=STREAM,
                           detail={"state": extra.get("state", 0)})
    store.close()
    return sid


def test_live_page_handles_window_without_face(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    session_with(config, Store(config["storage"]["database"]), face_ratio=0.2, p_safe=None, p_lelah=None, p_bahaya=None, pred=None)
    app = render("views/live.py", path, monkeypatch)
    assert not app.exception, [e.message for e in app.exception]
    assert "No face detected" in text(app)


def test_live_page_blinks_red_with_reason_and_gaze_instruction(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    session_with(config, Store(config["storage"]["database"]), state=2, pred=0, reason="Alarm stays on until you pass the awareness test")
    store = Store(config["storage"]["database"])
    state = store.engine_state()
    state["detail"]["ack"] = {"active": True, "held_s": 1.5, "hold_s": 3.0, "progress": 0.5, "reason": "Head drooping, look straight at the camera",
                              "passed": False}
    store.set_engine_state("SESI", user="A", session_id=state["session_id"], camera=True, serial=True, model_version="uji",
                           stream_url=STREAM, detail=state["detail"])
    store.close()
    html = text(render("views/live.py", path, monkeypatch))
    assert "Alarm stays on" in html and "Open your eyes and look at the camera for 3 seconds to turn off the alarm" in html
    assert "sg-blink" in html and "1.5 / 3 s" in html and "width:50%" in html and "Restarted from 0: Head drooping" in html


def test_live_page_shows_passed_after_gaze_test(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    session_with(config, Store(config["storage"]["database"]), state=1, pred=0)
    store = Store(config["storage"]["database"])
    state = store.engine_state()
    state["detail"]["ack"] = {"active": False, "passed": True, "held_s": 3.0, "hold_s": 3.0, "progress": 1.0, "reason": None,
                              "response_s": 4.2}
    store.set_engine_state("SESI", user="A", session_id=state["session_id"], camera=True, serial=True, model_version="uji",
                           stream_url=STREAM, detail=state["detail"])
    store.close()
    html = text(render("views/live.py", path, monkeypatch))
    assert "Passed" in html and "response time 4.2 seconds" in html and "width:100%" in html and "sg-card sg-blink" not in html


def test_live_page_shows_camera_problem_when_camera_lost(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    store = Store(config["storage"]["database"])
    store.set_engine_state("SIAGA", user="A", camera=False, serial=True, model_version="uji", stream_url=STREAM)
    store.close()
    html = text(render("views/live.py", path, monkeypatch))
    assert "Camera not active" in html and "Camera disconnected" in html and "STANDBY" in html


def test_sidebar_start_session_sends_command(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    profiles = Profiles(config["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", 0.3, 0.4)
    store = Store(config["storage"]["database"])
    store.set_engine_state("SIAGA", user="A", camera=True, serial=True, model_version="uji", stream_url=STREAM)
    store.close()
    app = render("views/live.py", path, monkeypatch)
    assert not app.button(key="act_start").disabled and app.button(key="act_stop").disabled
    app.button(key="act_start").click().run()
    store = Store(config["storage"]["database"])
    command = store.pending_commands()[-1]
    store.close()
    assert command["type"] == "start_session" and command["payload"] == {"user": "A"}


def test_calibration_page_starts_calibration_for_selected_user(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    Profiles(config["storage"]["profiles"]).create("Budi")
    store = Store(config["storage"]["database"])
    store.set_engine_state("SIAGA", user="Budi", camera=True, serial=True, model_version="uji", stream_url=STREAM)
    store.close()
    app = render("views/kalibrasi.py", path, monkeypatch)
    assert "has never been calibrated" in text(app)
    app.button(key="kal_mulai").click().run()
    store = Store(config["storage"]["database"])
    command = store.pending_commands()[-1]
    store.close()
    assert command["type"] == "calibrate" and command["payload"] == {"user": "Budi"}


def test_calibration_page_shows_progress_and_quality_checks(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    Profiles(config["storage"]["profiles"]).create("Budi")
    run = {
        "phase": "baseline", "attempt": 2, "max_attempts": 3, "reason": "Head not upright, look straight at the camera lens",
        "instruction": "Sit upright, look at the camera lens, eyes normally open", "message": "Measuring eye openness",
        "countdown": None, "progress": 0.4, "remaining_s": 20.0, "result": None,
        "checks": [{"kunci": "wajah", "nama": "Face detected the whole time", "status": "ok", "teks": "Face visible 100% of the time"},
                   {"kunci": "cahaya", "nama": "Enough light", "status": "warn", "teks": "Room is dark according to the LDR"}],
    }
    store = Store(config["storage"]["database"])
    store.set_engine_state("KALIBRASI", user="Budi", camera=True, serial=True, model_version="uji", stream_url=STREAM,
                           detail={"calibration": run})
    store.close()
    app = render("views/kalibrasi.py", path, monkeypatch)
    html = text(app)
    assert "Sit upright, look at the camera lens" in html and "Face detected the whole time" in html and "Room is dark" in html
    assert any("Head not upright" in w.value for w in app.warning)
    assert app.button(key="kal_batal")


def test_calibration_page_offers_start_session_after_success(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    profiles = Profiles(config["storage"]["profiles"])
    profiles.create("Budi")
    profiles.set_baseline("Budi", 0.3, 0.4)
    store = Store(config["storage"]["database"])
    store.set_engine_state("SIAGA", user="Budi", camera=True, serial=True, model_version="uji", stream_url=STREAM,
                           detail={"last_calibration": {"ok": True, "user": "Budi", "ear": 0.3, "pitch": 0.4, "ts": stamp()}})
    store.close()
    app = render("views/kalibrasi.py", path, monkeypatch)
    assert any("succeeded" in s.value for s in app.success)
    app.button(key="kal_mulai_sesi").click().run()
    store = Store(config["storage"]["database"])
    assert store.pending_commands()[-1]["type"] == "start_session"
    store.close()


def test_calibration_page_warns_about_old_and_night_calibration(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    profiles = Profiles(config["storage"]["profiles"])
    profiles.create("Budi")
    profiles.set_baseline("Budi", 0.3, 0.4)
    profile = profiles.load("Budi")
    profile["baseline"]["calibrated_at"] = "2026-01-02T23:30:00"
    profiles.save("Budi", profile)
    app = render("views/kalibrasi.py", path, monkeypatch)
    warnings = " ".join(w.value for w in app.warning)
    assert "days old" in warnings and "at night" in warnings


def test_calibration_page_creates_user_with_consent(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    app = render("views/kalibrasi.py", path, monkeypatch)
    app.text_input(key="baru_nama").set_value("Citra").run()
    assert app.button(key="baru_buat").disabled
    app.checkbox(key="baru_setuju").check().run()
    app.button(key="baru_buat").click().run()
    assert Profiles(config["storage"]["profiles"]).exists("Citra")


def test_pattern_page_marks_simulated_data_and_response_time(demo_config, monkeypatch):
    html = text(render("views/pola_kantuk.py", demo_config, monkeypatch))
    assert "SIMULATED DATA" in html and "Awareness test response time" in html


def test_report_page_lists_alarm_reasons(demo_config, monkeypatch):
    assert "Why the alarm went off" in text(render("views/laporan_sesi.py", demo_config, monkeypatch))


def test_model_page_shows_metrics_and_figures(demo_config, monkeypatch):
    app = render("views/model.py", demo_config, monkeypatch)
    html = text(app)
    assert "Macro F1" in html and "DANGER recall" in html and "Confusion matrix" in html


def test_assistant_without_key_falls_back_to_template(demo_config, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    app = render("views/asisten.py", demo_config, monkeypatch)
    app.sidebar.radio(key="penyedia").set_value("Gemini").run()
    app.text_input(key="pertanyaan").set_value("Why did the alarm go off?").run()
    assert not app.exception, [e.message for e in app.exception]
    assert any("GEMINI_API_KEY" in c.value for c in app.caption)
    assert any("buzzer sounded" in m.value or "never decided DANGER" in m.value for m in app.markdown)


def test_readiness_page_shows_refusal(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    profiles = Profiles(config["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", 0.21, 0.4)
    app = render("views/cek_kesiapan.py", path, monkeypatch)
    app.button(key="cek_mulai").click().run()
    store = Store(config["storage"]["database"])
    command = store.pending_commands()[-1]
    store.set_command(command["id"], "ditolak: profile A has no baseline yet, calibrate first while fresh")
    store.close()
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert command["type"] == "readiness" and command["payload"] == {"user": "A"}
    assert any("Rejected: profile A" in e.value for e in app.error)
