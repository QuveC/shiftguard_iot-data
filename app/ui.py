import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PYTHON_DIR = str(Path(__file__).resolve().parents[1] / "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import settings
from profiles import Profiles
from storage import Store
from summary import light_level

STATES = settings.STATES
COLORS = settings.COLORS
IDLE = "#616161"

CSS = """
<style>
.sg-card {border-radius: 18px; padding: 22px 28px; color: #fff; margin-bottom: 12px;}
.sg-state {font-size: 72px; font-weight: 800; line-height: 1.05; letter-spacing: 1px;}
.sg-sub {font-size: 20px; margin-top: 10px; opacity: .95;}
.sg-hint {font-size: 26px; font-weight: 700; margin-top: 14px;}
.sg-banner {background: #6A1B9A; color: #fff; padding: 8px 16px; border-radius: 10px; font-weight: 800;
            letter-spacing: 2px; text-align: center; margin-bottom: 12px;}
.sg-chip {display: inline-block; padding: 6px 12px; border-radius: 999px; margin: 0 6px 6px 0;
          border: 1px solid #ddd; font-size: 15px;}
.sg-dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px;}
[data-testid="stMetricValue"] {font-size: 2.1rem;}
</style>
"""


def page(title, heading=None):
    st.set_page_config(page_title=f"{title} · ShiftGuard", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(heading or title)


@st.cache_resource
def config():
    return settings.load()


@st.cache_resource
def store():
    return Store(settings.resolve(config()["storage"]["database"]))


@st.cache_resource
def profiles():
    return Profiles(settings.resolve(config()["storage"]["profiles"]))


def simulated(session):
    return session is not None and session["mode"] in settings.SIMULATED_MODES


def banner(text="MODE SIMULASI"):
    st.markdown(f'<div class="sg-banner">{text}</div>', unsafe_allow_html=True)


def card(title, subtitle="", color=IDLE, hint=""):
    hint_html = f'<div class="sg-hint">{hint}</div>' if hint else ""
    st.markdown(
        f'<div class="sg-card" style="background:{color}"><div class="sg-state">{title}</div>'
        f'<div class="sg-sub">{subtitle}</div>{hint_html}</div>',
        unsafe_allow_html=True,
    )


def chip(label, value, ok=None):
    color = "#9E9E9E" if ok is None else ("#2E7D32" if ok else "#C62828")
    return f'<span class="sg-chip"><span class="sg-dot" style="background:{color}"></span><b>{label}:</b> {value}</span>'


def age_s(ts):
    return (datetime.now() - pd.Timestamp(ts).to_pydatetime()).total_seconds()


def session_label(row):
    mode = "live" if row["mode"] == "live" else f"simulasi {row['mode']}"
    return f"#{row['id']} · {row['user']} · {str(row['started_at'])[:16].replace('T', ' ')} · {mode}"


def pick_session(key, modes=None):
    sessions = store().sessions(modes=modes)
    if sessions.empty:
        st.info("Belum ada sesi di database. Jalankan engine atau simulator dulu.")
        st.stop()
    labels = {int(row["id"]): session_label(row) for row in sessions.to_dict("records")}
    chosen = st.sidebar.selectbox("Pilih sesi", list(labels), format_func=labels.get, key=key)
    return store().session(chosen)


def user_names():
    return sorted(set(store().users()) | set(profiles().names()))


def pick_user(key):
    names = user_names()
    if not names:
        st.info("Belum ada pengguna. Buat pengguna di halaman Pengaturan atau jalankan simulator.")
        st.stop()
    return st.sidebar.selectbox("Pengguna", names, key=key)


def env_notes(temp, hum, ldr):
    env = config()["environment"]
    notes = []
    if temp is not None and not pd.isna(temp) and temp >= env["hot_c"]:
        notes.append("Ruangan hangat dapat menambah rasa kantuk.")
    if hum is not None and not pd.isna(hum) and hum >= env["humid_pct"]:
        notes.append("Udara lembap terasa pengap dan bisa membuat cepat lelah.")
    if light_level(ldr, env["ldr_bins"]) == "gelap":
        notes.append("Ruangan gelap meningkatkan risiko kantuk.")
    return notes


def light_text(ldr):
    level = light_level(ldr, config()["environment"]["ldr_bins"])
    return "-" if level is None else level.capitalize()


def number(value, fmt="{:.1f}", unit=""):
    if value is None or pd.isna(value):
        return "-"
    return fmt.format(value) + unit
