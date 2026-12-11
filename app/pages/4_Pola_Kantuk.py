from datetime import datetime

import pandas as pd
import streamlit as st

import ui
import charts
import patterns

ui.page("Pola Kantuk Saya")

cfg = ui.config()
user = ui.pick_user("pengguna_pola")
minimum = cfg["patterns"]["min_minutes"]


@st.cache_data(ttl=30, show_spinner=False)
def load(user):
    frame = ui.store().user_windows(user, ("live", "riwayat"))
    return patterns.prepare(frame, cfg), bool((frame["mode"] == "riwayat").any()) if not frame.empty else False


prepared, simulated = load(user)
if prepared.empty:
    st.info(
        f"Belum ada riwayat pemakaian untuk {user}. Halaman ini memakai riwayat pemakaian nyata dari engine selama beberapa hari. "
        f"Untuk demo: `python python/simulator.py --mode riwayat --user {user}`."
    )
    st.stop()
if simulated:
    ui.banner("DATA SIMULASI")

st.caption(
    "Ukuran yang dipakai selalu dibagi dengan lama pemakaian: episode BAHAYA per jam pemakaian dan persentase waktu LELAH. "
    f"Kelompok dengan data kurang dari {minimum} menit ditandai \"data belum cukup\" dan tidak disimpulkan."
)

hours = prepared["menit"].sum() / 60
a, b, c, d = st.columns(4)
a.metric("Total pemakaian", f"{hours:.1f} jam")
b.metric("Jumlah sesi", prepared["session_id"].nunique())
c.metric("Episode BAHAYA per jam", f"{patterns.overall_rate(prepared):.2f}")
d.metric("Waktu LELAH", f"{100 * prepared['menit_lelah'].sum() / prepared['menit'].sum():.0f}%")

headline = patterns.headline(prepared, cfg)
if headline:
    st.success(headline)
else:
    st.info("Data belum cukup untuk menyimpulkan jam atau durasi rawan.")

latest = ui.store().sessions(user=user, modes=("live",))
active = latest[latest["ended_at"].isna()].head(1)
if not active.empty:
    elapsed = (datetime.now() - pd.Timestamp(active.iloc[0]["started_at"]).to_pydatetime()).total_seconds() / 60
    for message in patterns.reminder(prepared, cfg, datetime.now(), elapsed):
        st.warning(message)

st.subheader("Risiko per jam dan hari")
rate, minutes = patterns.heatmap(prepared, minimum)
st.plotly_chart(charts.heatmap_figure(rate, minutes, patterns.WEEKDAYS), width="stretch")
st.caption(f"Sel abu-abu berarti data belum cukup (kurang dari {minimum} menit di jam dan hari itu).")

measure = st.radio("Ukuran", ["Episode BAHAYA per jam", "Persentase waktu LELAH"], horizontal=True)
column = "bahaya_per_jam" if measure.startswith("Episode") else "persen_lelah"
for key, title in (("durasi", "Lama bekerja dalam sesi"), ("suhu", "Kelompok suhu"), ("cahaya", "Kelompok cahaya")):
    table = patterns.risk(prepared, key, minimum)
    st.plotly_chart(charts.group_bars(table, key, column, f"{title} · {measure}"), width="stretch", config={"displayModeBar": False})

st.subheader("Waktu respons uji kesadaran")
trend = patterns.response_trend(ui.store().user_events(user, ("live", "riwayat"), ("uji_lulus",)))
if trend.empty:
    st.info("Belum ada uji kesadaran yang lulus.")
else:
    average = (trend["rata_rata"] * trend["jumlah"]).sum() / trend["jumlah"].sum()
    st.metric("Rata-rata dari masuk BAHAYA sampai lulus uji kedip", f"{average:.1f} detik", help=f"Dari {int(trend['jumlah'].sum())} kali uji.")
    st.plotly_chart(charts.response_figure(trend), width="stretch", config={"displayModeBar": False})
    st.caption("Makin lama waktu respons, makin sulit pengguna sadar penuh setelah alarm berbunyi.")

st.warning(
    "Ini pola keterkaitan dari data pribadi Anda, bukan bukti sebab-akibat. Jam, cahaya, dan suhu saling berkaitan: "
    "malam hari biasanya juga lebih gelap dan lebih dingin."
)
