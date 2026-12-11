import pandas as pd
import streamlit as st

import charts
import ui
from readiness import ISTIRAHAT, KURANG_FIT, SIAP

cfg = ui.config()
ui.page("Cek Kesiapan", f"Cek {cfg['readiness']['duration_s']} detik sebelum shift dengan baseline yang dikalibrasi saat Anda segar.")

VERDICT_COLORS = {SIAP: ui.COLORS[0], KURANG_FIT: ui.COLORS[1], ISTIRAHAT: ui.COLORS[2]}
STATUS_TEXT = {
    "baru": "Menunggu engine mengambil perintah. Pastikan engine (atau simulator skenario) sedang berjalan, karena cek ini memakai kamera.",
    "berjalan": "Cek sedang berjalan. Tatap kamera dengan santai sampai selesai.",
    "kedaluwarsa": "Perintah kedaluwarsa karena engine dimulai ulang. Tekan Mulai cek lagi.",
}

user = ui.pick_user("pengguna_cek")
profile = ui.profiles().load(user)
baseline = (profile or {}).get("baseline")

left, right = st.columns([1, 1.4], gap="large")
with left:
    if not baseline:
        ui.empty(f"{ui.esc(user)} belum punya baseline", "Kalibrasi dulu saat kondisi segar. Cek tidak boleh memakai baseline dari orang yang sedang lelah.",
                 [("views/kalibrasi.py", "Ke Kalibrasi", ":material/tune:")])
    eng = ui.engine()
    if st.button("Mulai cek", type="primary", icon=":material/fact_check:", width="stretch", disabled=not baseline, key="cek_mulai"):
        st.session_state["cek_id"] = ui.store().add_command("readiness", {"user": user})
    if not eng["running"]:
        st.caption("Engine belum berjalan. " + ui.ENGINE_HINT)
    st.caption("Batasan: cek 60 detik tidak menjamin Anda bebas kantuk sepanjang shift.")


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
        st.error(status[:1].upper() + status[1:] + ".")
        return
    text = STATUS_TEXT.get(status, f"Status perintah: {status}")
    if status == "berjalan":
        st.progress(min(1.0, ui.age_s(command["ts"]) / cfg["readiness"]["duration_s"]), text=text)
    else:
        st.info(text)


with left:
    progress()

history = ui.store().readiness(user)
with right:
    if history.empty:
        ui.empty("Belum ada riwayat cek", "Hasil cek pertama akan muncul di sini, lengkap dengan perbandingan dengan kondisi normal Anda.")
        st.stop()
    last = history.iloc[-1]
    ui.card(last["verdict"], f"Cek terakhir {str(last['ts'])[:16].replace('T', ' ')}", VERDICT_COLORS.get(last["verdict"], ui.IDLE))

own = ui.store().user_windows(user, ("live", "riwayat"))
safe = own[own["state"] == 0]
normal_perclos = None if safe.empty else 100 * safe["perclos"].mean()
normal_blink = None if safe.empty else safe["blink_count"].mean() / 3 * 60
with right:
    ui.stats([
        ("SAFE", f"{last['safe_pct']:.0f}%", "jendela aman", ui.COLORS[0]),
        ("LELAH", f"{last['lelah_pct']:.0f}%", "jendela lelah", ui.COLORS[1]),
        ("BAHAYA", f"{last['bahaya_pct']:.0f}%", "jendela bahaya", ui.COLORS[2]),
    ], columns=3)
    ui.stats([
        ("PERCLOS", f"{last['perclos']:.0f}%", "" if normal_perclos is None else f"normal Anda {normal_perclos:.0f}% ({last['perclos'] - normal_perclos:+.0f} poin)", None),
        ("Laju kedip", f"{last['blink_rate']:.0f}/menit", "" if normal_blink is None else f"normal Anda {normal_blink:.0f}/menit", None),
    ], columns=2)
    if normal_perclos is not None:
        st.caption("Normal Anda dihitung dari jendela SAFE di riwayat pemakaian.")

st.markdown("#### Tren cek dari hari ke hari")
ts = pd.to_datetime(history["ts"], format="ISO8601")
st.plotly_chart(charts.trend_figure(ts, history["safe_pct"], [VERDICT_COLORS.get(v, ui.IDLE) for v in history["verdict"]], history["verdict"]),
                width="stretch", config={"displayModeBar": False})
st.dataframe(
    history.assign(ts=history["ts"].str[:16].str.replace("T", " "))[["ts", "verdict", "safe_pct", "lelah_pct", "bahaya_pct", "perclos", "blink_rate"]]
    .rename(columns={"ts": "Waktu", "verdict": "Hasil", "safe_pct": "SAFE %", "lelah_pct": "LELAH %", "bahaya_pct": "BAHAYA %",
                     "perclos": "PERCLOS %", "blink_rate": "Kedip/menit"})
    .iloc[::-1],
    hide_index=True, width="stretch",
)
