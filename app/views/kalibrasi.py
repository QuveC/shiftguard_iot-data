from datetime import datetime

import pandas as pd
import streamlit as st

import ui
from calibration import CHECKS, INSTRUCTION
from profiles import CONSENT, valid_name

ui.page("Calibration", "Measure your eyes and head position while you are fresh, so the warnings are tuned to your face.")

RULES = ui.config()["calibration"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def night(hour):
    start, end = RULES["night_hours"]
    return hour >= start or hour < end


def date_text(when):
    return f"{when.day} {MONTHS[when.month - 1]} {when.year}"


def remember(user):
    st.session_state["pengguna"] = user
    eng = ui.engine()
    if eng["running"] and eng["mode"] == "SIAGA" and not eng["simulated"] and eng["user"] != user:
        ui.send("select_user", {"user": user}, "Select user")


def new_user(expanded):
    with st.expander("Create new user", expanded=expanded, icon=":material/person_add:"):
        name = st.text_input("User name or ID", max_chars=32, placeholder="e.g. Budi", key="baru_nama")
        st.caption(CONSENT)
        agree = st.checkbox("I have read the above and agree to the data being stored.", key="baru_setuju")
        if st.button("Create user", type="primary", disabled=not (agree and name), key="baru_buat"):
            if not valid_name(name):
                st.error("Names may only contain letters, numbers, underscores, or hyphens (up to 32 characters).")
            elif ui.profiles().exists(name):
                st.warning(f"User {name} already exists. Pick it from the list.")
            else:
                ui.profiles().create(name)
                st.session_state["kal_pengguna"] = name
                remember(name)
                st.rerun()


def choose_user():
    names = ui.real_users()
    if not names:
        ui.empty("No users yet", "Create a new user first. The data storage consent is shown before the profile is created.")
        new_user(True)
        return None
    current = st.session_state.get("kal_pengguna") or ui.selected_user()
    user = st.selectbox("User", names, index=names.index(current) if current in names else 0, key="kal_pengguna")
    if user != st.session_state.get("pengguna"):
        remember(user)
    new_user(False)
    return user


def profile_info(user):
    baseline = (ui.profiles().load(user) or {}).get("baseline")
    if not baseline:
        ui.empty(f"{ui.esc(user)} has never been calibrated", "Calibrate now while you are fresh, before starting a session.")
        return
    when = pd.Timestamp(baseline["calibrated_at"]).to_pydatetime()
    days = (datetime.now() - when).days
    ui.stats([
        ("Eye openness (EAR)", f"{baseline['ear']:.3f}", "open-eye reference", ui.ACCENT),
        ("Head position", f"{baseline['pitch']:.3f}", "upright-head reference", ui.ACCENT),
        ("Calibrated", date_text(when), f"at {when:%H:%M} · {days} days ago", None),
    ], columns=3)
    if not baseline.get("dkal"):
        st.caption("The 30-second eye pattern is not stored in the profile yet. The Readiness Check needs it, so calibrate again.")
    if days > RULES["stale_days"]:
        st.warning(f"The calibration is {days} days old. Recalibrate while you are fresh.")
    if night(when.hour):
        st.warning("The last calibration was done at night. Calibrate while you are fresh.")


def blocked(eng):
    if not eng["running"]:
        return "The engine is not running. " + ui.ENGINE_HINT
    if eng["simulated"]:
        return "The simulator does not use the camera. Run `python python/engine.py` for a real calibration."
    if eng["mode"] != "SIAGA":
        return "The engine is busy. Stop the session or wait for the check to finish, then calibrate."
    if not eng["camera"]:
        return "Camera disconnected. Connect the camera first."
    return None


@st.fragment(run_every=1)
def panel(user):
    eng = ui.engine()
    detail = eng["detail"] or {}
    run = detail.get("calibration") if eng["mode"] == "KALIBRASI" else None
    if run:
        st.markdown(f'<div class="sg-big">{ui.esc(run["instruction"])}</div>', unsafe_allow_html=True)
        if run["countdown"]:
            st.markdown(f'<div style="margin:10px 0"><span class="sg-count">{run["countdown"]}</span>'
                        f'<span style="font-size:1.2rem;margin-left:12px">measuring starts</span></div>', unsafe_allow_html=True)
        else:
            st.markdown(f"**{run['message']}**")
        st.progress(run["progress"], text=f"About {run['remaining_s']:.0f} seconds left · attempt {run['attempt']}/{run['max_attempts']}")
        if run["reason"] and run["attempt"] > 1:
            st.warning(f"Calibration restarted: {run['reason']}")
        ui.checks(run["checks"])
        if st.button("Cancel calibration", key="kal_batal", icon=":material/close:"):
            ui.send("cancel_calibration", {}, "Cancel calibration")
        return
    last = detail.get("last_calibration") or {}
    if eng["running"] and user and last.get("user") == user and last.get("ts") and ui.age_s(last["ts"]) < 900:
        if last["ok"]:
            st.success(f"Calibration for {user} succeeded and was saved to the profile. You can start a session right away.")
            if st.button("Start session", type="primary", key="kal_mulai_sesi", icon=":material/play_arrow:", width="stretch",
                         disabled=eng["mode"] != "SIAGA"):
                ui.send("start_session", {"user": user}, "Start session")
            return
        st.error(f"Calibration failed: {last['reason']}. Fix your position or the lighting, then try again.")
    st.markdown(f'<div class="sg-big">{INSTRUCTION}</div>', unsafe_allow_html=True)
    st.markdown(
        "1. A 3-second countdown; your face must be visible in the center.\n"
        "2. Eye openness and head position are measured for 3 seconds.\n"
        "3. Your normal eye pattern is measured for about 30 seconds.\n\n"
        "Quality is checked during calibration. If something is not right, calibration restarts with a clear reason."
    )
    ui.checks([{"nama": name, "status": "na", "teks": "Checked during calibration"} for _, name in CHECKS])
    if night(datetime.now().hour):
        st.info("It is night now. Calibrate while you are fresh, for example before your shift starts.")
    reason = blocked(eng) if user else "Select or create a user first."
    if st.button("Start calibration", type="primary", key="kal_mulai", icon=":material/tune:", width="stretch", disabled=reason is not None):
        ui.send("calibrate", {"user": user}, "Start calibration")
    if reason:
        st.caption(reason)


top_left, top_right = st.columns([1, 2], gap="large")
with top_left:
    chosen = choose_user()
with top_right:
    if chosen:
        profile_info(chosen)

left, right = st.columns([1.1, 1], gap="large")
with left:
    ui.live_video()
with right:
    panel(chosen)
