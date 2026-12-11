from datetime import datetime

import pandas as pd
import streamlit as st

import ui
import charts
import patterns
from summary import episode_count, episode_starts, rest_needed

ui.page("Live", "ShiftGuard · Live")


def calibrating(last):
    return isinstance(last["reason"], str) and last["reason"].startswith("Kalibrasi awal sesi")


@st.cache_data(ttl=60, show_spinner=False)
def user_patterns(user):
    frame = ui.store().user_windows(user, ("live", "riwayat"))
    return patterns.prepare(frame, ui.config())


def connection_chips(session, beat, running):
    simulated = ui.simulated(session)
    if simulated:
        camera = serial = ("Simulasi", None)
        model = ("Simulasi (tanpa model)", None)
    else:
        camera = ("Tersambung", True) if running and beat["camera"] else ("Terputus", False)
        serial = ("Tersambung", True) if running and beat["serial"] else ("Tidak tersambung, aktuator tidak dikendalikan", False)
        model = (session["model_version"] or "-", True)
    mode = f"Simulasi ({session['mode']})" if simulated else "Live"
    st.markdown(
        ui.chip("Engine", "berjalan" if running else "berhenti", running)
        + ui.chip("Kamera", *camera) + ui.chip("Serial ESP32", *serial)
        + ui.chip("Model", *model) + ui.chip("Mode", mode),
        unsafe_allow_html=True,
    )


def status_card(session, last, running):
    if last is None:
        ui.card("MENUNGGU", "Engine sedang kalibrasi atau belum ada jendela pertama.")
        return
    state = int(last["state"])
    since = str(session["started_at"])[11:16]
    if not running:
        ui.card(f"{ui.STATES[state]}", f"Status terakhir. Sesi #{session['id']} ({session['user']}) sudah berhenti.")
        return
    reason = last["reason"] if isinstance(last["reason"], str) and last["reason"] else ""
    if pd.isna(last["p_safe"]) and not calibrating(last):
        reason = "Wajah tidak terdeteksi di jendela terakhir. Status dipertahankan."
    subtitle = reason or f"Pengguna {session['user']} · sesi mulai {since}"
    hint = "Kedipkan mata 2 kali dengan cepat untuk mematikan alarm." if state == 2 else ""
    ui.card(ui.STATES[state], subtitle, ui.COLORS[state], hint)
    if state == 2 and st.button("Matikan alarm (darurat)", type="secondary"):
        ui.store().add_command("alarm_off", {"session_id": int(session["id"])})
        st.toast("Permintaan mematikan alarm dikirim ke engine.")


def advice(session, windows, running):
    cfg = ui.config()
    starts = windows.loc[episode_starts(windows["state"]).values, "ts"]
    rest, _ = rest_needed(starts, cfg["rest"]["bahaya_episodes"], cfg["rest"]["window_min"])
    if rest:
        st.error("Rekomendasi istirahat: ada 2 episode BAHAYA atau lebih dalam 30 menit. Berhenti dan istirahat dulu. "
                 "Ini saran di dashboard, aktuator tidak diubah.")
    if not running:
        return
    elapsed = (pd.Timestamp(windows["ts"].iloc[-1]) - pd.Timestamp(session["started_at"])).total_seconds() / 60
    for message in patterns.reminder(user_patterns(session["user"]), cfg, datetime.now(), elapsed):
        st.warning(message)


@st.fragment(run_every=1)
def live():
    store = ui.store()
    session = store.latest_session()
    if session is None:
        st.info("Belum ada sesi. Jalankan `python python/engine.py --user <nama>` dengan hardware, "
                "atau `python python/simulator.py --mode skenario` tanpa hardware.")
        return
    if ui.simulated(session):
        ui.banner()
    windows = store.windows(session["id"])
    beat = store.heartbeat(session["id"])
    running = session["ended_at"] is None and beat is not None and ui.age_s(beat["ts"]) <= ui.config()["status"]["stale_s"]
    last = None if windows.empty else windows.iloc[-1]
    connection_chips(session, beat, running)
    left, right = st.columns([3, 2])
    with left:
        status_card(session, last, running)
    with right:
        st.subheader("Probabilitas model")
        if last is not None and pd.isna(last["p_safe"]):
            st.write("Belum ada prediksi: kalibrasi awal sesi." if calibrating(last) else "Belum ada prediksi: wajah tidak terdeteksi.")
        elif last is not None:
            st.plotly_chart(charts.probability_bars(last["p_safe"], last["p_lelah"], last["p_bahaya"]),
                            width="stretch", config={"displayModeBar": False})
    if last is None:
        return
    advice(session, windows, running)
    duration = (pd.Timestamp(last["ts"]) - pd.Timestamp(session["started_at"])).total_seconds() / 60
    a, b, c, d = st.columns(4)
    a.metric("PERCLOS (3 detik terakhir)", ui.number(last["perclos"], "{:.0%}"))
    b.metric("Mata tertutup terlama", ui.number(last["longest_closure_s"], "{:.1f}", " detik"))
    c.metric("Menguap di sesi ini", f"{episode_count(windows['yawn'])} kali")
    d.metric("Lama sesi", f"{duration:.0f} menit")
    st.subheader("Lingkungan")
    e, f, g = st.columns(3)
    e.metric("Suhu", ui.number(last["temp"], "{:.1f}", " °C"))
    f.metric("Kelembapan", ui.number(last["hum"], "{:.0f}", "%"))
    g.metric("Cahaya", ui.light_text(last["ldr"]))
    g.caption(ui.number(last["ldr"], "Nilai LDR {:.0f} (makin tinggi makin gelap)"))
    notes = ui.env_notes(last["temp"], last["hum"], last["ldr"])
    if notes:
        st.info(" ".join(notes) + " Suhu, kelembapan, dan cahaya adalah faktor risiko, bukan bukti seseorang mengantuk.")


live()
