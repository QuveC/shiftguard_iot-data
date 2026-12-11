from datetime import datetime

import pandas as pd
import streamlit as st

import charts
import patterns
import ui
from summary import episode_count, episode_starts, rest_needed

ui.page("Live", "Real-time status from the camera, the ML model, and the environment sensors.")


def calibrating(last):
    return isinstance(last["reason"], str) and last["reason"].startswith(("Session start calibration", "Kalibrasi awal sesi"))


@st.cache_data(ttl=60, show_spinner=False)
def user_patterns(user):
    frame = ui.store().user_windows(user, ("live", "riwayat"))
    return patterns.prepare(frame, ui.config())


def current_session(eng):
    if eng["running"] and eng["session_id"] is not None:
        return ui.store().session(eng["session_id"])
    return None


def limit(session):
    return int(300 / max(float(session["step_s"] or 1.0), 0.5)) + 5


def tail(session):
    return ui.store().tail_windows(session["id"], limit(session))


def since_text(windows, state, full):
    states = windows["state"].tolist()
    start = len(states) - 1
    while start > 0 and states[start - 1] == state:
        start -= 1
    begin = pd.Timestamp(windows["ts"].iloc[start])
    minutes = (pd.Timestamp(windows["ts"].iloc[-1]) - begin).total_seconds() / 60
    if start == 0 and full:
        return f"For more than {minutes:.0f} min"
    return f"Since {begin:%H:%M} ({minutes:.0f} min)" if minutes >= 1 else f"Since {begin:%H:%M:%S}"


def idle(eng):
    detail = eng["detail"] or {}
    if not eng["running"]:
        ui.card("ENGINE OFF", "No engine or simulator is running.", ui.MODES["MATI"][1])
        ui.empty("Next step", "With hardware: <code>python python/engine.py</code>, then calibrate and start a session from the dashboard. "
                 "Without hardware: <code>python python/simulator.py --mode skenario</code>.",
                 [("views/kalibrasi.py", "Go to Calibration", ":material/tune:")])
        return
    if eng["mode"] == "KALIBRASI":
        calibration = detail.get("calibration") or {}
        ui.card("CALIBRATING", calibration.get("message", ""), ui.ACCENT, meta=f"User {eng['user'] or '-'}")
        st.page_link("views/kalibrasi.py", label="See calibration progress", icon=":material/tune:")
        return
    if eng["mode"] == "CEK_KESIAPAN":
        check = detail.get("check") or {}
        ui.card("READINESS CHECK", f"Look at the camera calmly. {check.get('remaining_s', 0):.0f} seconds left.", ui.PURPLE,
                meta=f"User {check.get('user', '-')}")
        return
    user = eng["user"]
    ui.card("STANDBY", "Camera on, actuators off (green LED). No session yet.", ui.IDLE,
            meta=f"User {user}" if user else "No user selected yet")
    last = detail.get("last_calibration") or {}
    if user and last.get("ok") and last.get("user") == user:
        ui.empty("Ready to start", f"Calibration for {ui.esc(user)} succeeded. Press <b>Start session</b> in the sidebar.")
    else:
        ui.empty("Next step", "Select or create a user and calibrate while you are fresh, then press <b>Start session</b>.",
                 [("views/kalibrasi.py", "Go to Calibration", ":material/tune:")])


@st.fragment(run_every=0.5)
def status_panel():
    eng = ui.engine()
    session = current_session(eng)
    if session is None:
        idle(eng)
        return
    windows = tail(session)
    if windows.empty:
        ui.card("WAITING", "Waiting for the first 3-second window from the engine.", ui.IDLE, meta=f"User {session['user']}")
        return
    last = windows.iloc[-1]
    if calibrating(last):
        progress = (eng["detail"] or {}).get("session_calibration") or {}
        ui.card("SESSION CALIBRATION", "Sit upright, look at the camera lens, eyes normally open. The model starts predicting after about 30 seconds.",
                ui.ACCENT, meta=f"{progress.get('rows', 0)}/{progress.get('needed', 10)} windows")
    else:
        state = int(last["state"])
        reason = last["reason"] if isinstance(last["reason"], str) and last["reason"] else ""
        if pd.isna(last["p_safe"]):
            reason = "No face detected in the last window. The state is kept."
        ack = (eng["detail"] or {}).get("ack")
        alarm = state == 2 or bool(ack and ack.get("active"))
        hint = ui.ACK_INSTRUCTION if alarm else ""
        ui.card(ui.STATES[2 if alarm else state], reason or "No notable signs of drowsiness.", ui.COLORS[2 if alarm else state], hint,
                meta=since_text(windows, state, len(windows) >= limit(session)), blink=alarm)
        ui.ack_panel(ack)
    if not pd.isna(last["p_safe"]):
        ui.bars([last["p_safe"], last["p_lelah"], last["p_bahaya"]])
    perclos = last["perclos"]
    perclos_color = None if pd.isna(perclos) else ui.COLORS[2 if perclos > 0.5 else 1 if perclos > 0.2 else 0]
    ui.stats([
        ("PERCLOS", ui.number(perclos, "{:.0%}"), "last 3 seconds", perclos_color),
        ("Longest eye closure", ui.number(last["longest_closure_s"], "{:.1f}", " s"), "last 3 seconds", None),
        ("Yawns", f"{episode_count(ui.store().yawns(session['id']))} times", "this session", None),
    ], columns=3)
    ui.stats(ui.env_cards(last["temp"], last["hum"], last["ldr"]), columns=3)


@st.fragment(run_every=3)
def trend_panel():
    eng = ui.engine()
    session = current_session(eng)
    if session is None:
        return
    windows = tail(session)
    if windows.empty or windows["p_safe"].isna().all():
        return
    cfg = ui.config()
    starts = windows.loc[episode_starts(windows["state"]).values, "ts"]
    rest, _ = rest_needed(starts, cfg["rest"]["bahaya_episodes"], cfg["rest"]["window_min"])
    if rest:
        st.error(f"Rest advice: {cfg['rest']['bahaya_episodes']} or more {ui.STATES[2]} episodes within {cfg['rest']['window_min']} minutes. "
                 "Stop and take a break. This is dashboard advice; the actuators are not changed.")
    elapsed = (pd.Timestamp(windows["ts"].iloc[-1]) - pd.Timestamp(session["started_at"])).total_seconds() / 60
    for message in patterns.reminder(user_patterns(session["user"]), cfg, datetime.now(), elapsed):
        st.warning(message)
    st.markdown("##### Last 5 minutes")
    st.plotly_chart(charts.mini_figure(windows), width="stretch", config={"displayModeBar": False})


left, right = st.columns([1.1, 1], gap="large")
with left:
    ui.live_video()
with right:
    status_panel()
trend_panel()
