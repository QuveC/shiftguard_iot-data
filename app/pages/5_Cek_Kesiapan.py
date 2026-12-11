import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from readiness import ISTIRAHAT, KURANG_FIT, SIAP

ui.page("Cek Kesiapan")

VERDICT_COLORS = {SIAP: ui.COLORS[0], KURANG_FIT: ui.COLORS[1], ISTIRAHAT: ui.COLORS[2]}
STATUS_TEXT = {
    "baru": "Menunggu engine mengambil perintah. Pastikan engine (atau simulator skenario) sedang berjalan, karena cek ini memakai kamera.",
    "berjalan": "Cek sedang berjalan. Tatap kamera dengan santai sampai selesai.",
    "kedaluwarsa": "Perintah kedaluwarsa karena engine dimulai ulang. Tekan Mulai cek lagi.",
}

cfg = ui.config()
user = ui.pick_user("pengguna_cek")
profile = ui.profiles().load(user)

st.markdown(
    f"Cek {cfg['readiness']['duration_s']} detik sebelum shift. Model menilai setiap jendela (digeser tiap 1 detik) dengan baseline yang dikalibrasi saat Anda segar."
)
st.caption("Batasan: cek 60 detik tidak menjamin Anda bebas kantuk sepanjang shift.")

has_baseline = bool(profile and profile.get("baseline"))
if not has_baseline:
    st.warning(
        f"Profil {user} belum punya baseline. Kalibrasi dulu saat kondisi segar: jalankan "
        f"`python python/engine.py --user {user}` dan tatap kamera dengan wajah netral selama 3 detik."
    )

if st.button("Mulai cek", type="primary", disabled=not has_baseline):
    st.session_state["cek_id"] = ui.store().add_command("readiness", {"user": user})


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
        elapsed = ui.age_s(command["ts"])
        st.progress(min(1.0, elapsed / cfg["readiness"]["duration_s"]), text=text)
    else:
        st.info(text)


progress()

history = ui.store().readiness(user)
if history.empty:
    st.info("Belum ada riwayat cek kesiapan.")
    st.stop()

last = history.iloc[-1]
ui.card(last["verdict"], f"Cek terakhir {str(last['ts'])[:16].replace('T', ' ')}", VERDICT_COLORS.get(last["verdict"], ui.IDLE))

own = ui.store().user_windows(user, ("live", "riwayat"))
safe = own[own["state"] == 0]
normal_perclos = None if safe.empty else 100 * safe["perclos"].mean()
normal_blink = None if safe.empty else safe["blink_count"].mean() / 3 * 60
a, b, c, d, e = st.columns(5)
a.metric("SAFE", f"{last['safe_pct']:.0f}%")
b.metric("LELAH", f"{last['lelah_pct']:.0f}%")
c.metric("BAHAYA", f"{last['bahaya_pct']:.0f}%")
d.metric("PERCLOS", f"{last['perclos']:.0f}%",
         None if normal_perclos is None else f"{last['perclos'] - normal_perclos:+.0f} poin", delta_color="inverse")
e.metric("Laju kedip", f"{last['blink_rate']:.0f}/menit",
         None if normal_blink is None else f"{last['blink_rate'] - normal_blink:+.0f}/menit", delta_color="off")
if normal_perclos is not None:
    st.caption(
        f"Selisih dibandingkan normal Anda, yang dihitung dari jendela SAFE di riwayat: "
        f"PERCLOS {normal_perclos:.0f}%, kedip {normal_blink:.0f} per menit."
    )

st.subheader("Tren cek dari hari ke hari")
ts = pd.to_datetime(history["ts"], format="ISO8601")
fig = go.Figure(go.Scatter(
    x=ts, y=history["safe_pct"], mode="lines+markers", line=dict(color="#90A4AE"),
    marker=dict(size=12, color=[VERDICT_COLORS.get(v, ui.IDLE) for v in history["verdict"]]),
    text=history["verdict"], hovertemplate="%{x|%d %b %H:%M}<br>%{text}<br>SAFE %{y:.0f}%<extra></extra>",
))
fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 102], ticksuffix="%", title="Jendela SAFE"))
st.plotly_chart(fig, width="stretch")
st.dataframe(
    history.assign(ts=history["ts"].str[:16].str.replace("T", " "))[["ts", "verdict", "safe_pct", "lelah_pct", "bahaya_pct", "perclos", "blink_rate"]]
    .rename(columns={"ts": "Waktu", "verdict": "Hasil", "safe_pct": "SAFE %", "lelah_pct": "LELAH %", "bahaya_pct": "BAHAYA %",
                     "perclos": "PERCLOS %", "blink_rate": "Kedip/menit"})
    .iloc[::-1],
    hide_index=True, width="stretch",
)
