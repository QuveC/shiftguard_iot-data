import os
import random

import pandas as pd
import pytest

import simulator
from fakes import Estimator
from features import FEATURES
from helpers import ROOT
from predictor import Predictor
from profiles import Profiles


def test_sampled_features_stay_in_valid_range():
    rng = random.Random(1)
    for state in (0, 1, 2):
        for _ in range(200):
            f = simulator.sample_features(state, rng)
            assert 0 <= f["perclos"] <= 1
            assert 0 <= f["longest_closure_s"] <= 3
            assert f["blink_count"] >= 0 and f["yawn"] == 0


def test_sampled_probabilities_sum_to_one():
    rng = random.Random(2)
    for state in (0, 1, 2):
        assert sum(simulator.sample_proba(state, rng)) == pytest.approx(1.0)


def test_history_mode_replaces_previous_run(store, cfg, explainer):
    profiles = Profiles(cfg["storage"]["profiles"])
    simulator.run_history(store, profiles, cfg, "Demo", days=3, seed=1, explainer=explainer)
    count = simulator.run_history(store, profiles, cfg, "Demo", days=3, seed=1, explainer=explainer)
    sessions = store.sessions(user="Demo")
    assert len(sessions) == count
    assert set(sessions["mode"]) == {"riwayat"}
    assert len(store.readiness("Demo")) == 3
    profile = profiles.load("Demo")
    assert profile["simulated"] is True and profile["baseline"]["ear"] == 0.21


def test_history_mode_refuses_real_user(store, cfg, explainer):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("Budi")
    with pytest.raises(SystemExit):
        simulator.run_history(store, profiles, cfg, "Budi", days=1, seed=1, explainer=explainer)


def test_scenario_gets_more_tired_and_holds_bahaya(store, cfg, explainer):
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, cfg, minutes=10, rng=random.Random(3), explainer=explainer)
    for second in range(scenario.total):
        scenario.step(second)
    windows = store.windows(sid)
    kinds = store.events(sid)["type"].tolist()
    assert len(windows) == 600
    assert (windows["state"].iloc[:180] == 0).mean() > 0.9
    assert (windows["state"].iloc[360:] > 0).mean() > 0.5
    assert kinds.count("masuk_bahaya") >= 3
    assert kinds.count("uji_lulus") >= kinds.count("masuk_bahaya") - 1
    held = windows[(windows["state"] == 2) & (windows["pred"] != 2)]
    assert not held.empty
    alerts = windows[windows["state"] > 0]
    assert alerts["reason"].notna().all() and windows.loc[windows["state"] == 0, "reason"].isna().all()
    holding = windows["reason"].str.startswith("Alarm stays on", na=False)
    assert holding.any() and (windows.loc[holding, "state"] == 2).all()
    events = store.events(sid)
    assert events.loc[events["type"] == "masuk_bahaya", "detail"].str.contains("DANGER probability").all()


def test_replay_predicts_every_dataset_row(store, cfg, tmp_path, explainer):
    rows = pd.read_csv(os.path.join(ROOT, "data", "dataset_v2.csv")).head(30)
    path = tmp_path / "dataset_v2.csv"
    rows.to_csv(path, index=False)
    predictor = Predictor(Estimator(), FEATURES, "uji")
    sid = simulator.run_replay(store, cfg, predictor, path, "Demo", speed=1.0, explainer=explainer, pause=lambda seconds: None)
    session = store.session(sid)
    windows = store.windows(sid)
    assert session["mode"] == "replay" and session["step_s"] == 3.0 and session["ended_at"]
    assert len(windows) == 30
    assert windows["p_safe"].notna().all()
    assert set(windows["state"]) <= {0, 1, 2}
    assert windows.loc[windows["state"] > 0, "reason"].notna().all()


def bahaya_scenario(store, cfg, explainer, profiles=None):
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, cfg, minutes=2, rng=random.Random(4), explainer=explainer, profiles=profiles)
    scenario.alarm.decide(0, [0.1, 0.1, 0.8])
    return sid, scenario


def test_alarm_off_command_releases_hold(store, cfg, explainer):
    sid, scenario = bahaya_scenario(store, cfg, explainer)
    command_id = store.add_command("alarm_off", {"session_id": sid})
    scenario.handle_commands(5)
    assert not scenario.alarm.active
    assert store.command(command_id)["status"] == "selesai"
    assert "alarm_darurat" in store.events(sid)["type"].tolist()


def test_alarm_off_without_alarm_is_ignored(store, cfg, explainer):
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, cfg, minutes=1, rng=random.Random(4), explainer=explainer)
    command_id = store.add_command("alarm_off", {"session_id": sid})
    scenario.handle_commands(1)
    assert store.command(command_id)["status"].startswith("diabaikan")


def test_readiness_command_runs_60_simulated_seconds(store, cfg, explainer):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("Demo", simulated=True)
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, cfg, minutes=2, rng=random.Random(8), explainer=explainer, profiles=profiles)
    command_id = store.add_command("readiness", {"user": "Demo"})
    for second in range(70):
        scenario.handle_commands(second)
        scenario.step(second)
        if second == 30:
            assert store.command(command_id)["status"] == "berjalan"
    assert store.command(command_id)["status"] == "selesai"
    result = store.readiness("Demo").iloc[-1]
    assert result["verdict"] == "Siap"
    assert result["safe_pct"] + result["lelah_pct"] + result["bahaya_pct"] == pytest.approx(100.0)


def test_readiness_command_refuses_real_user(store, cfg, explainer):
    profiles = Profiles(cfg["storage"]["profiles"])
    profiles.create("Budi")
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, cfg, minutes=1, rng=random.Random(8), explainer=explainer, profiles=profiles)
    command_id = store.add_command("readiness", {"user": "Budi"})
    scenario.handle_commands(0)
    assert store.command(command_id)["status"].startswith("ditolak")
    assert store.readiness("Budi").empty


def test_scenario_fills_engine_state_as_simulation(store, cfg, explainer):
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, cfg, minutes=1, rng=random.Random(4), explainer=explainer, user="Demo",
                                  stream_url="http://127.0.0.1:8765/stream")
    scenario.step(0)
    state = store.engine_state()
    assert state["mode"] == "SESI" and state["simulated"] == 1 and state["user"] == "Demo" and state["session_id"] == sid
    assert state["model_version"] == simulator.MODEL_VERSION and state["stream_url"].endswith("/stream")
    assert state["detail"]["state"] in (0, 1, 2)


def test_scenario_stops_from_dashboard_and_refuses_camera_commands(store, cfg, explainer):
    sid = store.start_session("Demo", "simulator:skenario", "simulasi", mode="skenario")
    scenario = simulator.Scenario(store, sid, cfg, minutes=1, rng=random.Random(4), explainer=explainer, user="Demo")
    calibrate = store.add_command("calibrate", {"user": "Budi"})
    stop = store.add_command("stop_session", {})
    scenario.run(speed=1000)
    assert store.command(stop)["status"] == "selesai" and store.windows(sid).empty
    assert store.command(calibrate)["status"].startswith("ditolak: the simulator does not use a camera")


def test_run_scenario_marks_engine_off_at_exit(store, cfg, explainer, monkeypatch):
    monkeypatch.setattr(simulator.Scenario, "run", lambda self, speed: None)
    simulator.run_scenario(store, cfg, "Demo", 1, 1.0, 1, explainer)
    assert store.engine_state()["mode"] == "MATI" and store.engine_state()["simulated"] == 1


def test_scenario_streams_placeholder_frames(store, cfg, explainer):
    from stream import FrameHub

    hub = FrameHub(width=320, fps=1000)
    simulator.wait(0.02, hub, 2, ["Status simulasi: BAHAYA"])
    assert hub.count >= 1 and hub.jpeg[:2] == b"\xff\xd8"


def test_scenario_session_ends_at_simulated_time(store, cfg, explainer, monkeypatch):
    monkeypatch.setattr(simulator, "wait", lambda *args, **kwargs: None)
    sid = simulator.run_scenario(store, cfg, "Demo", 2, 100.0, 1, explainer)
    session = store.session(sid)
    minutes = (pd.Timestamp(session["ended_at"]) - pd.Timestamp(session["started_at"])).total_seconds() / 60
    assert minutes == pytest.approx(2, abs=0.05)
