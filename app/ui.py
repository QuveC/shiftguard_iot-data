import html
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PYTHON_DIR = str(Path(__file__).resolve().parents[1] / "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import settings
from awareness import INSTRUCTION as ACK_INSTRUCTION
from launcher import LaunchError, Launcher
from profiles import Profiles
from readiness import label as verdict_label
from storage import Store
from summary import light_level

STATES = settings.STATES
COLORS = settings.COLORS
IDLE = settings.IDLE
ROYAL = "#2D5BE3"
NAVY = "#1B2F7A"
INK = "#1E2A4A"
MUTED = "#5B6788"
MIST = "#EEF2FC"
RULE = "#DCE3F4"
PAGE = "#F4F6FB"
LIFT = "0 1px 2px rgba(27,47,122,.06), 0 6px 18px rgba(27,47,122,.06)"
ACCENT = ROYAL
PURPLE = "#6D5BD0"
SURFACE = "#FFFFFF"
MODES = {
    "SIAGA": ("STANDBY", IDLE),
    "KALIBRASI": ("CALIBRATING", ACCENT),
    "SESI": ("SESSION", COLORS[0]),
    "CEK_KESIAPAN": ("READINESS CHECK", PURPLE),
    "MATI": ("ENGINE OFF", "#4B5563"),
}
PAGES = [
    ("views/live.py", "Live", ":material/videocam:"),
    ("views/kalibrasi.py", "Calibration", ":material/tune:"),
    ("views/cek_kesiapan.py", "Readiness Check", ":material/fact_check:"),
    ("views/riwayat.py", "History", ":material/timeline:"),
    ("views/laporan_sesi.py", "Session Report", ":material/summarize:"),
    ("views/pola_kantuk.py", "My Drowsiness Pattern", ":material/insights:"),
    ("views/model.py", "Model", ":material/model_training:"),
    ("views/asisten.py", "Assistant", ":material/forum:"),
    ("views/pengaturan.py", "Settings", ":material/settings:"),
]
ENGINE_HINT = ("Choose your name and press Start under Start ShiftGuard in the sidebar. From a terminal you can still run `python python/engine.py` (with hardware) "
               "or `python python/simulator.py --mode skenario` (without hardware).")
CAMERAS = {"ESP32-CAM (WiFi ShiftGuard-CAM)": None, "Laptop webcam": "0"}
HUNG_AFTER_S = 30
SIM_MODES = {"skenario": "scenario", "riwayat": "history", "replay": "replay"}
LIGHT = {"gelap": "dark", "sedang": "medium", "terang": "bright"}
STATUS_WORDS = {
    "baru": "waiting", "berjalan": "running", "selesai": "done", "ditolak": "rejected", "gagal": "failed",
    "diabaikan": "ignored", "kedaluwarsa": "expired", "dibatalkan": "cancelled",
}


CSS = f"""
<style>
.block-container, [data-testid="stMainBlockContainer"] {{padding-top: 4.2rem !important; max-width: 1560px;}}
[data-testid="stSidebarNav"] a {{border-radius: 10px; margin: 2px 4px;}}
[data-testid="stSidebarNav"] a span {{color: #FFFFFF !important;}}
[data-testid="stSidebarNav"] a:hover {{background: rgba(255,255,255,.12);}}
[data-testid="stSidebarNav"] a[aria-current="page"] {{background: #FFFFFF;}}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{color: {ROYAL} !important; font-weight: 700;}}
[data-testid="stSidebar"] hr {{border-color: rgba(255,255,255,.25);}}
[data-testid="stSidebar"] h4 {{color: #FFFFFF; font-weight: 700;}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{color: rgba(255,255,255,.82);}}
[data-testid="stSidebar"] button[kind="primary"] {{background: #FFFFFF; color: {ROYAL}; border: none; font-weight: 700;}}
[data-testid="stSidebar"] button[kind="primary"]:hover {{background: {MIST}; color: {NAVY};}}
[data-testid="stSidebar"] button[kind="primary"] p {{color: {ROYAL};}}
[data-testid="stSidebar"] button:disabled {{opacity: .55;}}
[data-testid="stSidebar"] [data-testid="stAlert"] {{background: #FFFFFF; border-radius: 10px;}}
[data-testid="stSidebar"] [data-testid="stAlert"] * {{color: {INK} !important;}}
.sg-header {{display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
  background: #FFFFFF; border-radius: 14px; padding: 14px 20px; margin-bottom: 14px; box-shadow: {LIFT};}}
.sg-brand {{font-size: 1.35rem; font-weight: 800; color: {ROYAL};}}
.sg-brand span {{font-weight: 500; color: {MUTED}; font-size: .9rem; margin-left: 10px;}}
.sg-badges {{display: flex; flex-wrap: wrap; gap: 8px; align-items: center;}}
.sg-badge {{display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px;
  background: {PAGE}; color: {INK}; font-size: .9rem; font-weight: 600; white-space: nowrap;}}
.sg-pill {{display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 800; font-size: .9rem;}}
.sg-dot {{width: 9px; height: 9px; border-radius: 50%; display: inline-block;}}
.sg-sim {{background: {PURPLE}; color: #FFFFFF; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: .9rem;}}
.sg-title {{font-size: 1.9rem; font-weight: 800; margin: 4px 0 6px 0; color: {NAVY};}}
.sg-lead {{color: {MUTED}; font-size: 1rem; margin: 0 0 16px 0; max-width: 72ch;}}
.sg-card {{border-radius: 14px; padding: 20px 24px; margin-bottom: 12px; box-shadow: {LIFT};}}
.sg-state {{font-size: 4.2rem; font-weight: 900; line-height: 1;}}
.sg-small .sg-state {{font-size: 1.6rem;}}
.sg-small .sg-sub {{font-size: 1.25rem; font-weight: 600;}}
.sg-sub {{font-size: 1.15rem; margin-top: 10px; opacity: .95;}}
.sg-meta {{font-size: .98rem; margin-top: 6px; opacity: .85; font-weight: 600;}}
.sg-hint {{font-size: 1.55rem; font-weight: 800; margin-top: 14px; padding: 10px 14px; border-radius: 12px; background: rgba(0,0,0,.2);}}
.sg-ack {{background: #FFFFFF; border-left: 6px solid {COLORS[2]}; border-radius: 14px; padding: 14px 18px; margin: 0 0 12px 0; box-shadow: {LIFT};}}
.sg-ack.ok {{border-left-color: {COLORS[0]};}}
.sg-ack .t {{display: flex; justify-content: space-between; align-items: baseline; font-size: 1.2rem; font-weight: 800; color: {NAVY};}}
.sg-ack .t b {{font-size: 2rem;}}
.sg-ack .s {{color: #A16207; margin-top: 6px; font-weight: 600;}}
.sg-ack .s.ok {{color: #15803D;}}
.sg-ack-bar {{height: 14px; background: {PAGE}; border-radius: 7px; overflow: hidden; margin-top: 10px;}}
.sg-ack-bar i {{display: block; height: 100%; background: {COLORS[0]}; transition: width .25s linear;}}
@keyframes sg-blink {{0%, 100% {{box-shadow: 0 0 0 0 rgba(239,68,68,.95); filter: brightness(1);}}
  50% {{box-shadow: 0 0 0 16px rgba(239,68,68,0); filter: brightness(1.15);}}}}
.sg-blink {{animation: sg-blink 1s ease-in-out infinite;}}
@media (prefers-reduced-motion: reduce) {{.sg-blink {{animation-duration: 2.5s;}} .sg-ack-bar i {{transition: none;}}}}
.sg-grid {{display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 14px; container-type: inline-size;}}
.sg-stat {{position: relative; background: #FFFFFF; border-radius: 14px; padding: 14px 16px 14px 70px; box-shadow: {LIFT}; min-height: 76px;}}
.sg-stat::before {{content: ""; position: absolute; left: 16px; top: 16px; width: 40px; height: 40px; border-radius: 10px;
  background: color-mix(in srgb, var(--c, {ROYAL}) 16%, #FFFFFF);
  box-shadow: inset 0 0 0 12px color-mix(in srgb, var(--c, {ROYAL}) 16%, #FFFFFF), inset 0 0 0 40px var(--c, {ROYAL});}}
.sg-stat .l {{font-size: .88rem; color: {MUTED}; font-weight: 500;}}
.sg-stat .v {{font-size: 1.7rem; font-weight: 800; color: {NAVY}; line-height: 1.2; margin-top: 2px;}}
.sg-stat .n {{font-size: .84rem; color: {MUTED}; margin-top: 2px;}}
@container (max-width: 560px) {{.sg-stat {{padding: 56px 14px 12px 14px;}} .sg-stat::before {{left: 14px; top: 12px; width: 34px; height: 34px; box-shadow: inset 0 0 0 10px color-mix(in srgb, var(--c, {ROYAL}) 16%, #FFFFFF), inset 0 0 0 34px var(--c, {ROYAL});}} .sg-stat .v {{font-size: 1.4rem;}}}}
.sg-bars {{background: #FFFFFF; border-radius: 14px; padding: 14px 18px; margin-bottom: 12px; box-shadow: {LIFT};}}
.sg-bars .h {{font-size: 1rem; color: {NAVY}; font-weight: 700; margin-bottom: 4px;}}
.sg-bar {{display: grid; grid-template-columns: 92px 1fr 58px; align-items: center; gap: 10px; margin: 7px 0; font-weight: 800;
  font-size: 1.05rem; color: {INK};}}
.sg-bar .t {{height: 20px; background: {PAGE}; border-radius: 8px; overflow: hidden;}}
.sg-bar .f {{height: 100%; border-radius: 8px;}}
.sg-bar .p {{text-align: right;}}
.sg-video {{border-radius: 14px; overflow: hidden; background: {NAVY}; line-height: 0; box-shadow: {LIFT};}}
.sg-video img {{width: 100%; display: block;}}
.sg-empty {{background: #FFFFFF; border-radius: 14px; padding: 18px 22px; margin-bottom: 12px; box-shadow: {LIFT};}}
.sg-empty .t {{font-size: 1.2rem; font-weight: 800; color: {NAVY};}}
.sg-empty .d {{color: {INK}; margin-top: 6px; font-size: 1rem; max-width: 75ch;}}
.sg-empty code {{background: {PAGE}; color: {NAVY};}}
.sg-checks {{list-style: none; padding: 0; margin: 0 0 12px 0;}}
.sg-checks li {{display: flex; gap: 10px; align-items: flex-start; padding: 10px 14px; margin-bottom: 8px; border-radius: 12px;
  background: #FFFFFF; box-shadow: {LIFT}; font-size: 1rem;}}
.sg-checks .i {{font-weight: 900; color: var(--c); min-width: 18px;}}
.sg-checks .n {{font-weight: 700; color: {NAVY};}}
.sg-checks .x {{color: {MUTED}; font-size: .92rem;}}
.sg-big {{font-size: 1.85rem; font-weight: 800; line-height: 1.25; color: {NAVY};}}
.sg-count {{font-size: 4.6rem; font-weight: 900; line-height: 1; color: {ROYAL};}}
[data-testid="stMain"] h3, [data-testid="stMain"] h4 {{color: {NAVY};}}
[data-testid="stMain"] [data-testid="stPlotlyChart"], [data-testid="stMain"] [data-testid="stImage"] {{
  background: #FFFFFF; border-radius: 14px; padding: 10px; box-shadow: {LIFT};}}
[data-testid="stMain"] [data-testid="stExpander"] details {{background: #FFFFFF; border-radius: 12px;}}
.st-key-alarm_box button {{background: #DC2626 !important; color: #fff !important; border: none !important; font-weight: 800 !important;}}
.st-key-alarm_box button p {{color: #fff !important;}}
.st-key-alarm_box button:disabled {{background: rgba(255,255,255,.18) !important; opacity: 1 !important;}}
.st-key-alarm_box button:disabled p {{color: rgba(255,255,255,.7) !important;}}
[data-testid="stMetricValue"] {{font-size: 2.1rem; color: {NAVY};}}
</style>
"""


def page(title, lead=""):
    st.set_page_config(page_title=f"{title} · ShiftGuard", page_icon="🛡️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    header()
    with st.sidebar:
        controls()
    st.markdown(f'<div class="sg-title">{esc(title)}</div>' + (f'<div class="sg-lead">{esc(lead)}</div>' if lead else ""),
                unsafe_allow_html=True)


def esc(value):
    return html.escape(str(value))


@st.cache_resource
def config():
    return settings.load()


@st.cache_resource
def store():
    return Store(settings.resolve(config()["storage"]["database"]))


@st.cache_resource
def profiles():
    return Profiles(settings.resolve(config()["storage"]["profiles"]))


@st.cache_resource
def launcher():
    return Launcher(settings.resolve(config()["storage"]["database"]).parent)


def age_s(ts):
    return (datetime.now() - pd.Timestamp(ts).to_pydatetime()).total_seconds()


def engine():
    row = store().engine_state()
    if row is None:
        return {"running": False, "mode": "MATI", "user": None, "session_id": None, "camera": 0, "serial": 0,
                "model_version": None, "stream_url": None, "simulated": 0, "detail": {}, "ts": None}
    row["running"] = row["mode"] != "MATI" and age_s(row["ts"]) <= config()["status"]["stale_s"]
    if not row["running"]:
        row["mode"] = "MATI"
    return row


def text_color(hex_color):
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return INK if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#FFFFFF"


def dot(label, ok):
    color = IDLE if ok is None else (COLORS[0] if ok else COLORS[2])
    return f'<span class="sg-badge"><span class="sg-dot" style="background:{color}"></span>{esc(label)}</span>'


def pill(text, color):
    return f'<span class="sg-pill" style="background:{color};color:{text_color(color)}">{esc(text)}</span>'


def header_html(eng):
    label, color = MODES.get(eng["mode"], MODES["MATI"])
    if eng["mode"] == "SESI" and eng["detail"].get("state") is not None:
        color = COLORS[int(eng["detail"]["state"])]
    running = eng["running"]
    badges = [pill(label, color), f'<span class="sg-badge">User: <b>{esc(eng["user"] or "-")}</b></span>']
    badges += [
        dot("Camera", bool(eng["camera"]) if running else False),
        dot("Serial", bool(eng["serial"]) if running else False),
        dot("Model", bool(running and eng["model_version"])),
    ]
    if running and eng["simulated"]:
        badges.append('<span class="sg-sim">SIMULATION MODE</span>')
    return (f'<div class="sg-header"><div class="sg-brand">ShiftGuard<span>Drowsiness monitoring for shift workers</span></div>'
            f'<div class="sg-badges">{"".join(badges)}</div></div>')


@st.fragment(run_every=2)
def header():
    st.markdown(header_html(engine()), unsafe_allow_html=True)


def send(kind, payload=None, label=None):
    command_id = store().add_command(kind, payload or {})
    st.session_state["sg_cmd"] = (command_id, label or kind)
    return command_id


def status_text(status):
    word, _, detail = str(status).partition(":")
    label = STATUS_WORDS.get(word.strip(), word.strip())
    return f"{label}: {detail.strip()}" if detail.strip() else label


def verdict_text(verdict):
    return verdict_label(verdict)


def feedback():
    pending = st.session_state.get("sg_cmd")
    if not pending:
        return
    command = store().command(pending[0])
    if command is None:
        return
    status = command["status"]
    if status == "baru":
        st.caption(f"⏳ {pending[1]}: waiting for the engine to pick up the command.")
    elif status.startswith(("ditolak", "gagal", "diabaikan", "kedaluwarsa")):
        st.warning(f"{pending[1]}: {status_text(status)}")
    else:
        st.caption(f"✅ {pending[1]}: {status_text(status)}")


def selected_user(eng=None):
    eng = eng or engine()
    return st.session_state.get("pengguna") or eng["user"]


def start_panel():
    st.markdown("#### Start ShiftGuard")
    names = real_users()
    if not names:
        st.caption("No users yet. Create one on the Calibration page first (the data consent is shown there).")
        st.page_link("views/kalibrasi.py", label="Create user", icon=":material/person_add:")
        return
    current = selected_user()
    user = st.selectbox("Who is using ShiftGuard?", names, index=names.index(current) if current in names else 0, key="login_user")
    camera = st.radio("Camera", list(CAMERAS), key="login_camera")
    pending = bool(st.session_state.get("sg_launch"))
    if st.button("Start", key="login_start", type="primary", icon=":material/login:", width="stretch", disabled=pending):
        st.session_state.pop("sg_launch_failed", None)
        try:
            launcher().start(CAMERAS[camera])
        except LaunchError as error:
            st.warning(str(error))
        else:
            st.session_state["pengguna"] = user
            st.session_state["sg_launch"] = {"user": user, "at": datetime.now().isoformat(timespec="seconds")}


def follow_launch(eng):
    launch = st.session_state.get("sg_launch")
    if not launch:
        return
    if eng["running"] and not eng["simulated"] and pd.Timestamp(eng["ts"]) >= pd.Timestamp(launch["at"]):
        st.session_state.pop("sg_launch")
        user = launch["user"]
        if eng["mode"] != "SIAGA":
            return
        if (profiles().load(user) or {}).get("baseline"):
            send("start_session", {"user": user}, f"Start session for {user}")
        else:
            send("select_user", {"user": user}, f"Select {user}")
            st.session_state["sg_need_calibration"] = user
        return
    if not launcher().running():
        st.session_state.pop("sg_launch")
        st.session_state["sg_launch_failed"] = launcher().log_tail() or ["The engine closed without any message."]
        return
    st.caption("⏳ Starting the engine: loading the model and opening the camera and Serial port...")


def launch_messages(eng):
    failed = st.session_state.get("sg_launch_failed")
    if failed and not eng["running"]:
        st.error("The engine stopped right after starting. Last messages:")
        st.code("\n".join(failed), language=None)
    user = st.session_state.get("sg_need_calibration")
    if user and eng["running"] and eng["mode"] in ("SIAGA", "KALIBRASI"):
        st.info(f"{user} has no calibration yet. Calibrate while fresh, then press Start session.")
        st.page_link("views/kalibrasi.py", label="Go to Calibration", icon=":material/tune:")
    elif user:
        st.session_state.pop("sg_need_calibration")


def hung(eng):
    info = launcher().info() or {}
    if eng["running"] or st.session_state.get("sg_launch") or not launcher().running():
        return False
    return age_s(info.get("started") or datetime.now().isoformat()) > HUNG_AFTER_S


def stop_panel(eng):
    if eng["running"] and not eng["simulated"]:
        with st.popover("Stop engine", icon=":material/power_settings_new:", width="stretch"):
            st.write("Ends the running session, turns off all actuators (green LED, relays off, buzzer quiet), and closes the camera.")
            if st.button("Yes, stop the engine", key="engine_stop", width="stretch"):
                send("shutdown", {}, "Stop engine")
    if hung(eng):
        st.warning("The engine process is still open but has stopped responding.")
        if st.button("Force stop", key="engine_kill", width="stretch"):
            launcher().kill()
            st.caption("Process closed. Unplug and replug the ESP32 USB cable if an actuator is still on.")


@st.fragment(run_every=2)
def controls():
    eng = engine()
    running, mode, simulated = eng["running"], eng["mode"], bool(eng["simulated"])
    session = running and eng["session_id"] is not None
    user = selected_user(eng)
    follow_launch(eng)
    if not running and not st.session_state.get("sg_launch"):
        start_panel()
    launch_messages(eng)
    st.markdown("#### Engine controls")
    if st.button("Start session", key="act_start", type="primary", icon=":material/play_arrow:", width="stretch",
                 disabled=not (running and mode == "SIAGA" and not simulated and user)):
        send("start_session", {"user": user}, "Start session")
    if st.button("Stop session", key="act_stop", icon=":material/stop:", width="stretch", disabled=not session):
        send("stop_session", {}, "Stop session")
    st.page_link("views/kalibrasi.py", label="Calibration", icon=":material/tune:")
    st.page_link("views/cek_kesiapan.py", label="Readiness Check", icon=":material/fact_check:")
    with st.container(key="alarm_box"):
        with st.popover("Turn off alarm (emergency)", icon=":material/notifications_off:", disabled=not session, width="stretch"):
            st.write("The alarm is normally turned off by opening your eyes and looking at the camera for 3 seconds. "
                     "Use this button only if the camera has a problem or during a demo.")
            if st.button("Yes, turn off the alarm", key="alarm_confirm", width="stretch"):
                send("alarm_off", {"session_id": eng["session_id"]}, "Turn off alarm")
    stop_panel(eng)
    feedback()
    if not running:
        st.caption("The engine is not running. " + ENGINE_HINT)
    elif not user and not simulated:
        st.caption("Select or create a user on the Calibration page before starting a session.")


def card(title, subtitle="", color=IDLE, hint="", meta="", blink=False, small=False):
    ink = text_color(color)
    parts = [f'<div class="sg-state">{esc(title)}</div>']
    if meta:
        parts.append(f'<div class="sg-meta">{esc(meta)}</div>')
    if subtitle:
        parts.append(f'<div class="sg-sub">{esc(subtitle)}</div>')
    if hint:
        parts.append(f'<div class="sg-hint">{esc(hint)}</div>')
    css = "sg-card" + (" sg-blink" if blink else "") + (" sg-small" if small else "")
    st.markdown(f'<div class="{css}" style="background:{color};color:{ink}">{"".join(parts)}</div>', unsafe_allow_html=True)


def ack_panel(ack):
    if not ack:
        return
    hold = float(ack.get("hold_s") or 3.0)
    held = float(ack.get("held_s") or 0.0)
    width = 100 * min(1.0, held / hold)
    if ack.get("passed"):
        response = ack.get("response_s")
        note = "Alarm turned off" + (f", response time {response:.1f} seconds" if response is not None else "")
        body = f'<div class="t">Passed <b>{hold:.0f} / {hold:.0f} s</b></div><div class="s ok">{esc(note)}</div>'
        css = "sg-ack ok"
    else:
        reason = ack.get("reason")
        note = f'<div class="s">Restarted from 0: {esc(reason)}</div>' if reason else ""
        body = f'<div class="t">Look at the camera <b>{held:.1f} / {hold:.0f} s</b></div>{note}'
        css = "sg-ack"
    st.markdown(f'<div class="{css}">{body}<div class="sg-ack-bar"><i style="width:{width:.0f}%"></i></div></div>',
                unsafe_allow_html=True)


def stat(label, value, note="", color=None):
    style = f' style="--c:{color}"' if color else ""
    note_html = f'<div class="n">{esc(note)}</div>' if note else ""
    return f'<div class="sg-stat"{style}><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>{note_html}</div>'


def stats(items, columns=None):
    style = f' style="grid-template-columns:repeat({columns},1fr)"' if columns else ""
    st.markdown(f'<div class="sg-grid"{style}>{"".join(stat(*item) for item in items)}</div>', unsafe_allow_html=True)


def bars(values, title="Model probabilities"):
    rows = []
    for code, name in STATES.items():
        value = values[code]
        rows.append(f'<div class="sg-bar"><span style="color:{COLORS[code]}">{name}</span><div class="t">'
                    f'<div class="f" style="width:{100 * value:.0f}%;background:{COLORS[code]}"></div></div>'
                    f'<span class="p">{value:.0%}</span></div>')
    st.markdown(f'<div class="sg-bars"><div class="h">{esc(title)}</div>{"".join(rows)}</div>', unsafe_allow_html=True)


CHECK_STYLE = {"ok": ("✓", COLORS[0]), "warn": ("!", COLORS[1]), "fail": ("!", COLORS[1]), "na": ("•", IDLE)}


def checks(items):
    rows = []
    for item in items:
        icon, color = CHECK_STYLE.get(item["status"], CHECK_STYLE["na"])
        rows.append(f'<li style="--c:{color}"><span class="i">{icon}</span><span><span class="n">{esc(item["nama"])}</span><br>'
                    f'<span class="x">{esc(item["teks"])}</span></span></li>')
    st.markdown(f'<ul class="sg-checks">{"".join(rows)}</ul>', unsafe_allow_html=True)


def empty(title, text, links=()):
    st.markdown(f'<div class="sg-empty"><div class="t">{esc(title)}</div><div class="d">{text}</div></div>', unsafe_allow_html=True)
    if links:
        columns = st.columns(len(links))
        for column, (path, label, icon) in zip(columns, links):
            column.page_link(path, label=label, icon=icon)


def banner(text="SIMULATION MODE"):
    st.markdown(f'<div style="margin-bottom:10px"><span class="sg-sim">{esc(text)}</span></div>', unsafe_allow_html=True)


def camera_problem(eng):
    if not eng["running"]:
        return "The engine is not running", ENGINE_HINT
    if not eng["stream_url"]:
        return ("Camera view is turned off",
                "Set `stream.show_camera: true` in `config.yaml`, then run the engine without `--no-stream`.")
    if not eng["camera"] and (eng.get("detail") or {}).get("reconnecting"):
        return ("Reconnecting camera...",
                "No new image from the camera for more than 3 seconds. The engine reconnects by itself; the session, model, and alarm keep running. "
                "If it does not come back within about 30 seconds, check the ESP32-CAM power and the ShiftGuard-CAM WiFi.")
    if not eng["camera"]:
        return ("Camera disconnected",
                "Make sure the ESP32-CAM is on, the laptop is connected to the ShiftGuard-CAM WiFi, and no other app has the stream open. "
                "The engine tries to reconnect by itself.")
    return None


def video(eng):
    problem = camera_problem(eng)
    if problem:
        title, fix = problem
        st.markdown(
            f'<div class="sg-empty" style="min-height:260px"><div class="t">📷 Camera not active</div>'
            f'<div class="d"><b>{esc(title)}.</b></div><div class="d">{fix}</div></div>',
            unsafe_allow_html=True,
        )
        return False
    st.markdown(f'<div class="sg-video"><img src="{esc(eng["stream_url"])}" alt="ShiftGuard live camera"></div>',
                unsafe_allow_html=True)
    note = "Simulator placeholder image, not the camera." if eng["simulated"] else "The image is only shown live and is never saved."
    st.caption(note)
    return True


@st.fragment(run_every=3)
def live_video():
    video(engine())


def simulated(session):
    return session is not None and session["mode"] in settings.SIMULATED_MODES


def session_label(row):
    mode = "live" if row["mode"] == "live" else f"simulation {SIM_MODES.get(row['mode'], row['mode'])}"
    return f"#{row['id']} · {row['user']} · {str(row['started_at'])[:16].replace('T', ' ')} · {mode}"


def no_session():
    empty("No sessions yet", "Data appears here after the first session runs. Calibrate first, then press <b>Start session</b>. "
          "Without hardware: <code>python python/simulator.py --mode skenario</code>.",
          [("views/kalibrasi.py", "Go to Calibration", ":material/tune:"), ("views/live.py", "Go to Live", ":material/videocam:")])


def pick_session(key, modes=None):
    sessions = store().sessions(modes=modes)
    if sessions.empty:
        no_session()
        st.stop()
    labels = {int(row["id"]): session_label(row) for row in sessions.to_dict("records")}
    chosen = st.sidebar.selectbox("Select session", list(labels), format_func=labels.get, key=key)
    return store().session(chosen)


def user_names():
    return sorted(set(store().users()) | set(profiles().names()))


def real_users():
    result = []
    for name in profiles().names():
        profile = profiles().load(name) or {}
        if not profile.get("simulated"):
            result.append(name)
    return result


def pick_user(key, names=None):
    names = user_names() if names is None else names
    if not names:
        empty("No users yet", "Create a new user on the Calibration page, or run the simulator for demo data.",
              [("views/kalibrasi.py", "Create user", ":material/person_add:")])
        st.stop()
    current = selected_user()
    index = names.index(current) if current in names else 0
    return st.sidebar.selectbox("User", names, index=index, key=key)


def env_note(kind, value):
    env = config()["environment"]
    if value is None or pd.isna(value):
        return "No sensor data yet", None
    if kind == "temp":
        return ("Warm, may increase drowsiness", COLORS[1]) if value >= env["hot_c"] else ("Normal", COLORS[0])
    if kind == "hum":
        return ("Humid and stuffy, tiring faster", COLORS[1]) if value >= env["humid_pct"] else ("Normal", COLORS[0])
    level = light_level(value, env["ldr_bins"])
    if level == "gelap":
        return "Dark, higher drowsiness risk", COLORS[1]
    return "Normal", COLORS[0]


def env_cards(temp, hum, ldr):
    temp_note, temp_color = env_note("temp", temp)
    hum_note, hum_color = env_note("hum", hum)
    ldr_note, ldr_color = env_note("ldr", ldr)
    return [
        ("Temperature", number(temp, "{:.1f}", " °C"), temp_note, temp_color),
        ("Humidity", number(hum, "{:.0f}", "%"), hum_note, hum_color),
        ("Light", light_text(ldr), ldr_note if ldr is None or pd.isna(ldr) else f"{ldr_note} · LDR {ldr:.0f}", ldr_color),
    ]


def env_notes(temp, hum, ldr):
    notes = []
    for kind, value in (("temp", temp), ("hum", hum), ("ldr", ldr)):
        text, color = env_note(kind, value)
        if color == COLORS[1]:
            notes.append(text)
    return notes


def light_text(ldr):
    level = light_level(ldr, config()["environment"]["ldr_bins"])
    return "-" if level is None else LIGHT.get(level, level).capitalize()


def number(value, fmt="{:.1f}", unit=""):
    if value is None or pd.isna(value):
        return "-"
    return fmt.format(value) + unit
