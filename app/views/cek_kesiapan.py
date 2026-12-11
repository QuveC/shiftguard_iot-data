import pandas as pd
import streamlit as st

import charts
import ui
from readiness import ISTIRAHAT, KURANG_FIT, SIAP

cfg = ui.config()
ui.page("Readiness Check", f"A {cfg['readiness']['duration_s']}-second check before your shift, using the baseline calibrated while you were fresh.")

VERDICT_COLORS = {SIAP: ui.COLORS[0], KURANG_FIT: ui.COLORS[1], ISTIRAHAT: ui.COLORS[2]}
STATUS_TEXT = {
    "baru": "Waiting for the engine to pick up the command. Make sure the engine (or the scenario simulator) is running, because this check uses the camera.",
    "berjalan": "The check is running. Look at the camera calmly until it finishes.",
    "kedaluwarsa": "The command expired because the engine was restarted. Press Start check again.",
}

user = ui.pick_user("pengguna_cek")
profile = ui.profiles().load(user)
baseline = (profile or {}).get("baseline")

left, right = st.columns([1, 1.4], gap="large")
with left:
    if not baseline:
        ui.empty(f"{ui.esc(user)} has no baseline yet", "Calibrate first while fresh. The check must not use a baseline taken while tired.",
                 [("views/kalibrasi.py", "Go to Calibration", ":material/tune:")])
    eng = ui.engine()
    if st.button("Start check", type="primary", icon=":material/fact_check:", width="stretch", disabled=not baseline, key="cek_mulai"):
        st.session_state["cek_id"] = ui.store().add_command("readiness", {"user": user})
    if not eng["running"]:
        st.caption("The engine is not running. " + ui.ENGINE_HINT)
    st.caption("Limitation: a 60-second check does not guarantee you stay alert for the whole shift.")


@st.fragment(run_every=1)
def progress():
    command_id = st.session_state.get("cek_id")
    if command_id is None:
        return
    command = ui.store().command(command_id)
    if command is None:
        return
    status = command["status"]
    if status == "selesai":
        del st.session_state["cek_id"]
        st.rerun()
    if status.startswith(("ditolak", "gagal")):
        text = ui.status_text(status)
        st.error(text[:1].upper() + text[1:] + ".")
        return
    text = STATUS_TEXT.get(status, f"Command status: {ui.status_text(status)}")
    if status == "berjalan":
        st.progress(min(1.0, ui.age_s(command["ts"]) / cfg["readiness"]["duration_s"]), text=text)
    else:
        st.info(text)


with left:
    progress()

history = ui.store().readiness(user)
with right:
    if history.empty:
        ui.empty("No checks yet", "The first check result will appear here, together with a comparison to your normal condition.")
        st.stop()
    last = history.iloc[-1]
    ui.card(ui.verdict_text(last["verdict"]), f"Last check {str(last['ts'])[:16].replace('T', ' ')}", VERDICT_COLORS.get(last["verdict"], ui.IDLE))

own = ui.store().user_windows(user, ("live", "riwayat"))
safe = own[own["state"] == 0]
normal_perclos = None if safe.empty else 100 * safe["perclos"].mean()
normal_blink = None if safe.empty else safe["blink_count"].mean() / 3 * 60
with right:
    ui.stats([
        (ui.STATES[0], f"{last['safe_pct']:.0f}%", "safe windows", ui.COLORS[0]),
        (ui.STATES[1], f"{last['lelah_pct']:.0f}%", "drowsy windows", ui.COLORS[1]),
        (ui.STATES[2], f"{last['bahaya_pct']:.0f}%", "danger windows", ui.COLORS[2]),
    ], columns=3)
    ui.stats([
        ("PERCLOS", f"{last['perclos']:.0f}%", "" if normal_perclos is None else f"your normal {normal_perclos:.0f}% ({last['perclos'] - normal_perclos:+.0f} points)", None),
        ("Blink rate", f"{last['blink_rate']:.0f}/min", "" if normal_blink is None else f"your normal {normal_blink:.0f}/min", None),
    ], columns=2)
    if normal_perclos is not None:
        st.caption("Your normal is computed from SAFE windows in your usage history.")

st.markdown("#### Check trend over the days")
ts = pd.to_datetime(history["ts"], format="ISO8601")
st.plotly_chart(charts.trend_figure(ts, history["safe_pct"], [VERDICT_COLORS.get(v, ui.IDLE) for v in history["verdict"]],
                                     history["verdict"].map(ui.verdict_text)),
                width="stretch", config={"displayModeBar": False})
st.dataframe(
    history.assign(ts=history["ts"].str[:16].str.replace("T", " "), verdict=history["verdict"].map(ui.verdict_text))
    [["ts", "verdict", "safe_pct", "lelah_pct", "bahaya_pct", "perclos", "blink_rate"]]
    .rename(columns={"ts": "Time", "verdict": "Result", "safe_pct": f"{ui.STATES[0]} %", "lelah_pct": f"{ui.STATES[1]} %",
                     "bahaya_pct": f"{ui.STATES[2]} %", "perclos": "PERCLOS %", "blink_rate": "Blinks/min"})
    .iloc[::-1],
    hide_index=True, width="stretch",
)
