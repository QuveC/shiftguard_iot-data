from datetime import datetime

import pandas as pd
import streamlit as st

import charts
import patterns
import ui
from summary import episode_count, episode_starts, rest_needed

ui.page("Live", "Status real-time dari kamera, model ML, dan sensor lingkungan.")


def calibrating(last):
    return isinstance(last["reason"], str) and last["reason"].startswith("Kalibrasi awal sesi")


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
        return f"Sudah lebih dari {minutes:.0f} menit"
    return f"Sejak {begin:%H.%M} ({minutes:.0f} menit)" if minutes >= 1 else f"Sejak {begin:%H.%M.%S}"


def idle(eng):
    detail = eng["detail"] or {}
    if not eng["running"]:
        ui.card("ENGINE MATI", "Belum ada engine atau simulator yang berjalan.", ui.MODES["MATI"][1])
        ui.empty("Langkah berikutnya", "Dengan hardware: <code>python python/engine.py</code>, lalu kalibrasi dan mulai sesi dari dashboard. "
                 "Tanpa hardware: <code>python python/simulator.py --mode skenario</code>.",
                 [("views/kalibrasi.py", "Ke Kalibrasi", ":material/tune:")])
        return
    if eng["mode"] == "KALIBRASI":
        calibration = detail.get("calibration") or {}
        ui.card("KALIBRASI", calibration.get("message", ""), ui.ACCENT, meta=f"Pengguna {eng['user'] or '-'}")
        st.page_link("views/kalibrasi.py", label="Lihat progres kalibrasi", icon=":material/tune:")
        return
    if eng["mode"] == "CEK_KESIAPAN":
        check = detail.get("check") or {}
        ui.card("CEK KESIAPAN", f"Tatap kamera dengan santai. {check.get('remaining_s', 0):.0f} detik lagi.", ui.PURPLE,
                meta=f"Pengguna {check.get('user', '-')}")
        return
    user = eng["user"]
    ui.card("SIAGA", "Kamera aktif, aktuator mati (LED hijau). Belum ada sesi.", ui.IDLE,
            meta=f"Pengguna {user}" if user else "Belum ada pengguna dipilih")
    last = detail.get("last_calibration") or {}
    if user and last.get("ok") and last.get("user") == user:
        ui.empty("Siap memulai", f"Kalibrasi {ui.esc(user)} berhasil. Tekan <b>Mulai sesi</b> di sidebar.")
    else:
        ui.empty("Langkah berikutnya", "Pilih atau buat pengguna dan lakukan kalibrasi saat kondisi segar, lalu tekan <b>Mulai sesi</b>.",
                 [("views/kalibrasi.py", "Ke Kalibrasi", ":material/tune:")])


@st.fragment(run_every=0.5)
def status_panel():
    eng = ui.engine()
    session = current_session(eng)
    if session is None:
        idle(eng)
        return
    windows = tail(session)
    if windows.empty:
        ui.card("MENUNGGU", "Menunggu jendela 3 detik pertama dari engine.", ui.IDLE, meta=f"Pengguna {session['user']}")
        return
    last = windows.iloc[-1]
    if calibrating(last):
        progress = (eng["detail"] or {}).get("session_calibration") or {}
        ui.card("KALIBRASI SESI", "Duduk tegak, tatap lensa kamera, mata terbuka normal. Model mulai memprediksi setelah sekitar 30 detik.",
                ui.ACCENT, meta=f"{progress.get('rows', 0)}/{progress.get('needed', 10)} jendela")
    else:
        state = int(last["state"])
        reason = last["reason"] if isinstance(last["reason"], str) and last["reason"] else ""
        if pd.isna(last["p_safe"]):
            reason = "Wajah tidak terdeteksi di jendela terakhir. Status dipertahankan."
        ack = (eng["detail"] or {}).get("ack")
        alarm = state == 2 or bool(ack and ack.get("active"))
        hint = ui.ACK_INSTRUCTION if alarm else ""
        ui.card(ui.STATES[2 if alarm else state], reason or "Tidak ada tanda kantuk yang menonjol.", ui.COLORS[2 if alarm else state], hint,
                meta=since_text(windows, state, len(windows) >= limit(session)), blink=alarm)
        ui.ack_panel(ack)
    if not pd.isna(last["p_safe"]):
        ui.bars([last["p_safe"], last["p_lelah"], last["p_bahaya"]])
    perclos = last["perclos"]
    perclos_color = None if pd.isna(perclos) else ui.COLORS[2 if perclos > 0.5 else 1 if perclos > 0.2 else 0]
    ui.stats([
        ("PERCLOS", ui.number(perclos, "{:.0%}"), "3 detik terakhir", perclos_color),
        ("Mata tertutup terlama", ui.number(last["longest_closure_s"], "{:.1f}", " dtk"), "3 detik terakhir", None),
        ("Menguap", f"{episode_count(ui.store().yawns(session['id']))} kali", "selama sesi ini", None),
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
        st.error("Rekomendasi istirahat: ada 2 episode BAHAYA atau lebih dalam 30 menit. Berhenti dan istirahat dulu. "
                 "Ini saran di dashboard, aktuator tidak diubah.")
    elapsed = (pd.Timestamp(windows["ts"].iloc[-1]) - pd.Timestamp(session["started_at"])).total_seconds() / 60
    for message in patterns.reminder(user_patterns(session["user"]), cfg, datetime.now(), elapsed):
        st.warning(message)
    st.markdown("##### 5 menit terakhir")
    st.plotly_chart(charts.mini_figure(windows), width="stretch", config={"displayModeBar": False})


left, right = st.columns([1.1, 1], gap="large")
with left:
    ui.live_video()
with right:
    status_panel()
trend_panel()
