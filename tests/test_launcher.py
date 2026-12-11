import json
import os

import pytest
import streamlit as st

import engine
import ui
from launcher import ENGINE, LaunchError, Launcher
from profiles import Profiles
from storage import Store
from test_app import render, write_config
from test_service import command, snapshot, start, statuses
from fakes import frames


class Process:
    def __init__(self, pid=4321):
        self.pid = pid


class Popen:
    def __init__(self):
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        return Process()


def make(tmp_path, alive=lambda pid: True):
    popen = Popen()
    return Launcher(tmp_path, python="py", popen=popen, is_alive=alive), popen


def test_start_runs_engine_in_background_and_saves_pid(tmp_path):
    launcher, popen = make(tmp_path, alive=lambda pid: False)
    info = launcher.start("0")
    args, kwargs = popen.calls[0]
    assert args == ["py", "-u", str(ENGINE), "--source", "0"]
    assert kwargs["cwd"] == str(ENGINE.parents[1]) and kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert json.loads((tmp_path / "engine.pid").read_text())["pid"] == 4321 and info["source"] == "0"


def test_default_camera_and_port_come_from_config(tmp_path):
    launcher, popen = make(tmp_path, alive=lambda pid: False)
    launcher.start()
    assert popen.calls[0][0] == ["py", "-u", str(ENGINE)]
    assert launcher.command(port="COM7")[-2:] == ["--port", "COM7"]


def test_second_engine_is_refused_while_first_is_alive(tmp_path):
    launcher, popen = make(tmp_path, alive=lambda pid: False)
    launcher.start()
    launcher.is_alive = lambda pid: True
    with pytest.raises(LaunchError):
        launcher.start()
    assert len(popen.calls) == 1


def test_dead_process_is_not_running(tmp_path):
    launcher, _ = make(tmp_path, alive=lambda pid: False)
    assert not launcher.running()
    launcher.start()
    assert not launcher.running()


def test_log_tail_skips_library_noise(tmp_path):
    launcher, _ = make(tmp_path)
    (tmp_path / "engine.log").write_text(
        "W0000 00:00 inference_feedback_manager.cc] noise\nINFO: Created TensorFlow Lite delegate\n"
        "Cannot open the camera: 0\n", encoding="utf-8")
    assert launcher.log_tail() == ["Cannot open the camera: 0"]


def test_this_process_is_alive():
    from launcher import alive
    assert alive(os.getpid()) and not alive(None)


def test_shutdown_command_stops_engine_and_sends_zero(cfg):
    seen = []
    session_id, _, port = start(cfg, frames(2) + [command(cfg, "shutdown")] + frames(2) + [snapshot(cfg, seen)] + frames(30))
    assert seen == [] and session_id is None
    assert ("shutdown", "selesai") in statuses(cfg)
    store = Store(cfg["storage"]["database"])
    assert store.engine_state()["mode"] == "MATI"
    store.close()
    assert port.writes and port.writes[-1] == b"0"


def test_shutdown_during_session_ends_session(cfg):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("Budi")
    profiles.set_baseline("Budi", 0.3, 0.0)
    stream = frames(2) + [command(cfg, "start_session", {"user": "Budi"})] + frames(3) + [command(cfg, "shutdown")] + frames(30)
    session_id, _, port = start(cfg, stream)
    store = Store(cfg["storage"]["database"])
    assert store.session(session_id)["ended_at"] is not None
    store.close()
    assert port.writes[-1] == b"0"


class FakeLauncher:
    def __init__(self, alive=False):
        self.started = []
        self.alive = alive

    def start(self, source=None, port=None):
        self.started.append(source)
        self.alive = True
        return {"pid": 1}

    def running(self):
        return self.alive

    def info(self):
        return {"pid": 1, "started": "2020-01-01T00:00:00"} if self.alive else None

    def log_tail(self, lines=12):
        return ["Cannot open the camera: 0"]

    def kill(self):
        self.alive = False


def with_launcher(monkeypatch, fake):
    monkeypatch.setattr(ui, "launcher", lambda: fake)


def test_sidebar_start_launches_engine_for_chosen_user(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    Profiles(config["storage"]["profiles"]).create("Budi")
    Profiles(config["storage"]["profiles"]).create("Sari")
    fake = FakeLauncher()
    with_launcher(monkeypatch, fake)
    app = render("views/live.py", path, monkeypatch)
    app.selectbox(key="login_user").select("Sari").run()
    app.radio(key="login_camera").set_value("Laptop webcam").run()
    app.button(key="login_start").click().run()
    assert fake.started == ["0"] and app.session_state["sg_launch"]["user"] == "Sari"
    assert app.session_state["pengguna"] == "Sari"


def test_started_engine_gets_session_command_when_user_is_calibrated(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    profiles = Profiles(config["storage"]["profiles"])
    profiles.create("Budi")
    profiles.set_baseline("Budi", 0.3, 0.0)
    fake = FakeLauncher()
    with_launcher(monkeypatch, fake)
    app = render("views/live.py", path, monkeypatch)
    app.button(key="login_start").click().run()
    store = Store(config["storage"]["database"])
    store.set_engine_state("SIAGA", camera=True, serial=True, model_version="uji", stream_url="http://127.0.0.1:8765/stream")
    store.close()
    app.run()
    store = Store(config["storage"]["database"])
    commands = store.pending_commands()
    store.close()
    assert [(c["type"], c["payload"]) for c in commands] == [("start_session", {"user": "Budi"})]
    assert "sg_launch" not in app.session_state


def test_started_engine_asks_for_calibration_when_user_has_none(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    Profiles(config["storage"]["profiles"]).create("Budi")
    fake = FakeLauncher()
    with_launcher(monkeypatch, fake)
    app = render("views/live.py", path, monkeypatch)
    app.button(key="login_start").click().run()
    store = Store(config["storage"]["database"])
    store.set_engine_state("SIAGA", camera=True, serial=True, model_version="uji", stream_url="http://127.0.0.1:8765/stream")
    store.close()
    app.run()
    store = Store(config["storage"]["database"])
    commands = store.pending_commands()
    store.close()
    assert [c["type"] for c in commands] == ["select_user"]
    assert any("no calibration yet" in info.value for info in app.info)


def test_engine_that_dies_at_start_shows_its_last_messages(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    Profiles(config["storage"]["profiles"]).create("Budi")
    fake = FakeLauncher()
    with_launcher(monkeypatch, fake)
    app = render("views/live.py", path, monkeypatch)
    app.button(key="login_start").click().run()
    fake.alive = False
    app.run()
    assert app.error and "Cannot open the camera: 0" in app.code[0].value


def test_stop_button_sends_shutdown_and_start_is_hidden_while_running(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    Profiles(config["storage"]["profiles"]).create("Budi")
    store = Store(config["storage"]["database"])
    store.set_engine_state("SIAGA", user="Budi", camera=True, serial=True, model_version="uji", stream_url="http://127.0.0.1:8765/stream")
    store.close()
    with_launcher(monkeypatch, FakeLauncher(alive=True))
    app = render("views/live.py", path, monkeypatch)
    assert not [b for b in app.button if b.key == "login_start"]
    app.button(key="engine_stop").click().run()
    store = Store(config["storage"]["database"])
    assert store.pending_commands()[-1]["type"] == "shutdown"
    store.close()


def test_hung_engine_can_be_force_stopped(tmp_path, monkeypatch):
    config, path = write_config(tmp_path)
    Profiles(config["storage"]["profiles"]).create("Budi")
    fake = FakeLauncher(alive=True)
    with_launcher(monkeypatch, fake)
    app = render("views/live.py", path, monkeypatch)
    app.button(key="engine_kill").click().run()
    assert not fake.alive
