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

PAGES = [
    "app/Live.py",
    "app/pages/1_Riwayat.py",
    "app/pages/2_Laporan_Sesi.py",
    "app/pages/3_Model.py",
    "app/pages/4_Pola_Kantuk.py",
    "app/pages/5_Cek_Kesiapan.py",
    "app/pages/6_Asisten.py",
    "app/pages/7_Pengaturan.py",
]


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
    scenario = simulator.Scenario(store, sid, config, minutes=10, rng=random.Random(5), explainer=explainer)
    for second in range(scenario.total):
        scenario.step(second)
    store.close()
    return path


@pytest.fixture(scope="module")
def empty_config(tmp_path_factory):
    return write_config(tmp_path_factory.mktemp("empty"))[1]


def render(page, config_path, monkeypatch):
    monkeypatch.setenv("SHIFTGUARD_CONFIG", str(config_path))
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(os.path.join(ROOT, page), default_timeout=60).run()
    st.cache_resource.clear()
    st.cache_data.clear()
    return app


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_simulated_data(page, demo_config, monkeypatch):
    app = render(page, demo_config, monkeypatch)
    assert not app.exception, [e.message for e in app.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_empty_database(page, empty_config, monkeypatch):
    app = render(page, empty_config, monkeypatch)
    assert not app.exception, [e.message for e in app.exception]


def test_live_page_shows_simulation_label_and_state(demo_config, monkeypatch):
    app = render("app/Live.py", demo_config, monkeypatch)
    html = " ".join(m.value for m in app.markdown)
    assert "MODE SIMULASI" in html
    assert any(state in html for state in ("SAFE", "LELAH", "BAHAYA"))


def test_live_page_handles_window_without_face(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    store = Store(config["storage"]["database"])
    sid = store.start_session("A", "http://cam", "uji", mode="live")
    store.add_window(sid, window(stamp(), face_ratio=0.2, p_safe=None, p_lelah=None, p_bahaya=None, pred=None))
    store.beat(sid, camera=True, serial=True)
    store.close()
    app = render("app/Live.py", path, monkeypatch)
    assert not app.exception, [e.message for e in app.exception]
    assert "Wajah tidak terdeteksi" in " ".join(m.value for m in app.markdown)


def test_pattern_page_marks_simulated_data(demo_config, monkeypatch):
    app = render("app/pages/4_Pola_Kantuk.py", demo_config, monkeypatch)
    assert "DATA SIMULASI" in " ".join(m.value for m in app.markdown)


def test_live_page_shows_reason_and_blink_instruction(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    store = Store(config["storage"]["database"])
    sid = store.start_session("A", "http://cam", "uji", mode="live")
    store.add_window(sid, window(stamp(), state=2, pred=0, reason="Alarm bertahan sampai Anda lulus uji kesadaran"))
    store.beat(sid, camera=True, serial=True)
    store.close()
    app = render("app/Live.py", path, monkeypatch)
    html = " ".join(m.value for m in app.markdown)
    assert "Alarm bertahan" in html and "Kedipkan mata 2 kali" in html
    assert any(b.label == "Matikan alarm (darurat)" for b in app.button)


def test_report_page_lists_alarm_reasons(demo_config, monkeypatch):
    app = render("app/pages/2_Laporan_Sesi.py", demo_config, monkeypatch)
    assert "Kenapa alarm berbunyi" in [h.value for h in app.subheader]


def test_pattern_page_shows_response_time(demo_config, monkeypatch):
    app = render("app/pages/4_Pola_Kantuk.py", demo_config, monkeypatch)
    assert "Waktu respons uji kesadaran" in [h.value for h in app.subheader]


def test_assistant_without_key_falls_back_to_template(demo_config, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    app = render("app/pages/6_Asisten.py", demo_config, monkeypatch)
    app.sidebar.radio[0].set_value("Gemini").run()
    app.text_input(key="pertanyaan").set_value("Kenapa tadi alarm bunyi?").run()
    assert not app.exception, [e.message for e in app.exception]
    assert any("GEMINI_API_KEY" in c.value for c in app.caption)
    assert any("Buzzer berbunyi" in m.value or "tidak pernah memutuskan BAHAYA" in m.value for m in app.markdown)


def test_readiness_page_shows_refusal(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    profiles = Profiles(config["storage"]["profiles"])
    profiles.create("A")
    profiles.set_baseline("A", 0.21, 0.4)
    app = render("app/pages/5_Cek_Kesiapan.py", path, monkeypatch)
    app.button[0].click().run()
    store = Store(config["storage"]["database"])
    command = store.pending_commands()[-1]
    store.set_command(command["id"], "ditolak: profil A belum punya baseline, kalibrasi dulu saat segar")
    store.close()
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert command["type"] == "readiness" and command["payload"] == {"user": "A"}
    assert any("Ditolak: profil A" in e.value for e in app.error)
