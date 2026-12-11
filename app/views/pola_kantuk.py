from datetime import datetime

import pandas as pd
import streamlit as st

import charts
import patterns
import ui

ui.page("Pola Kantuk Saya", "Kapan dan dalam kondisi apa Anda paling rawan, dihitung dari riwayat pemakaian dan selalu dibagi lama pemakaian.")

cfg = ui.config()
user = ui.pick_user("pengguna_pola")
minimum = cfg["patterns"]["min_minutes"]


@st.cache_data(ttl=30, show_spinner=False)
def load(user):
    frame = ui.store().user_windows(user, ("live", "riwayat"))
    return patterns.prepare(frame, cfg), bool((frame["mode"] == "riwayat").any()) if not frame.empty else False


prepared, simulated = load(user)
if prepared.empty:
    ui.empty(f"Belum ada riwayat untuk {ui.esc(user)}",
             "Halaman ini memakai riwayat pemakaian nyata selama beberapa hari. Untuk demo: "
             f"<code>python python/simulator.py --mode riwayat --user {ui.esc(user)}</code>.",
             [("views/live.py", "Ke Live", ":material/videocam:")])
    st.stop()
if simulated:
    ui.banner("DATA SIMULASI")

hours = prepared["menit"].sum() / 60
ui.stats([
    ("Total pemakaian", f"{hours:.1f} jam", "dari riwayat", None),
    ("Jumlah sesi", prepared["session_id"].nunique(), "live dan riwayat", None),
    ("BAHAYA per jam", f"{patterns.overall_rate(prepared):.2f}", "episode per jam pemakaian", ui.COLORS[2]),
    ("Waktu LELAH", f"{100 * prepared['menit_lelah'].sum() / prepared['menit'].sum():.0f}%", "dari seluruh pemakaian", ui.COLORS[1]),
])

headline = patterns.headline(prepared, cfg)
if headline:
    ui.card("Pola Anda", headline, ui.PURPLE, small=True)
else:
    st.info("Data belum cukup untuk menyimpulkan jam atau durasi rawan.")

latest = ui.store().sessions(user=user, modes=("live",))
active = latest[latest["ended_at"].isna()].head(1)
if not active.empty:
    elapsed = (datetime.now() - pd.Timestamp(active.iloc[0]["started_at"]).to_pydatetime()).total_seconds() / 60
    for message in patterns.reminder(prepared, cfg, datetime.now(), elapsed):
        st.warning(message)

st.caption(f"Kelompok dengan data kurang dari {minimum} menit ditandai \"data belum cukup\" dan tidak disimpulkan.")
st.markdown("#### Risiko per jam dan hari")
rate, minutes = patterns.heatmap(prepared, minimum)
st.plotly_chart(charts.heatmap_figure(rate, minutes, patterns.WEEKDAYS), width="stretch")
st.caption(f"Sel kosong berarti data belum cukup (kurang dari {minimum} menit di jam dan hari itu).")

measure = st.radio("Ukuran", ["Episode BAHAYA per jam", "Persentase waktu LELAH"], horizontal=True)
column = "bahaya_per_jam" if measure.startswith("Episode") else "persen_lelah"
first, second = st.columns(2, gap="large")
groups = (("durasi", "Lama bekerja dalam sesi"), ("suhu", "Kelompok suhu"), ("cahaya", "Kelompok cahaya"))
for index, (key, title) in enumerate(groups):
    target = first if index % 2 == 0 else second
    table = patterns.risk(prepared, key, minimum)
    target.plotly_chart(charts.group_bars(table, key, column, f"{title} · {measure}"), width="stretch", config={"displayModeBar": False})

st.markdown("#### Waktu respons uji kesadaran")
trend = patterns.response_trend(ui.store().user_events(user, ("live", "riwayat"), ("uji_lulus",)))
if trend.empty:
    st.caption("Belum ada uji kesadaran yang lulus.")
else:
    average = (trend["rata_rata"] * trend["jumlah"]).sum() / trend["jumlah"].sum()
    ui.stats([("Rata-rata waktu respons", f"{average:.1f} dtk", f"dari {int(trend['jumlah'].sum())} kali uji kesadaran", ui.ACCENT)], columns=3)
    st.plotly_chart(charts.response_figure(trend), width="stretch", config={"displayModeBar": False})
    st.caption("Makin lama waktu respons, makin sulit pengguna sadar penuh setelah alarm berbunyi.")

st.warning(
    "Ini pola keterkaitan dari data pribadi Anda, bukan bukti sebab-akibat. Jam, cahaya, dan suhu saling berkaitan: "
    "malam hari biasanya juga lebih gelap dan lebih dingin."
)
