import pandas as pd
import streamlit as st

import charts
import ui
from summary import event_text

ui.page("Riwayat", "Probabilitas kantuk, PERCLOS, suhu, dan cahaya sepanjang sesi, beserta kejadian dan alasan peringatan.")

session = ui.pick_session("sesi_riwayat")
if ui.simulated(session):
    ui.banner()
windows = ui.store().windows(session["id"])
events = ui.store().events(session["id"])

if windows.empty:
    ui.empty("Sesi ini belum punya data", "Jendela 3 detik pertama belum tercatat. Pilih sesi lain di sidebar.")
    st.stop()

duration = (pd.Timestamp(windows["ts"].iloc[-1]) - pd.Timestamp(session["started_at"])).total_seconds() / 60
counts = windows["state"].value_counts()
ui.stats([
    ("Pengguna", session["user"], f"sesi #{session['id']}", None),
    ("Mulai", str(session["started_at"])[11:16], str(session["started_at"])[:10], None),
    ("Durasi", f"{duration:.0f} menit", f"{len(windows)} jendela", None),
    ("Jendela BAHAYA", int(counts.get(2, 0)), "dari model", ui.COLORS[2]),
])
st.plotly_chart(charts.session_figure(windows), width="stretch")

left, right = st.columns(2, gap="large")
with left:
    st.markdown("#### Daftar kejadian")
    shown = events[~events["type"].isin(["mulai_sesi", "selesai_sesi"])]
    if shown.empty:
        st.caption("Tidak ada kejadian di sesi ini.")
    else:
        st.dataframe(pd.DataFrame({
            "Waktu": shown["ts"].str[11:19],
            "Kejadian": [event_text(kind, detail) for kind, detail in zip(shown["type"], shown["detail"])],
        }), hide_index=True, width="stretch")
with right:
    st.markdown("#### Alasan peringatan")
    alerts = windows[(windows["state"] > 0) & windows["reason"].notna()]
    if alerts.empty:
        st.caption("Tidak ada peringatan LELAH atau BAHAYA di sesi ini.")
    else:
        st.dataframe(
            pd.DataFrame({"Waktu": alerts["ts"].str[11:19], "Status": alerts["state"].map(ui.STATES), "Alasan": alerts["reason"]}),
            hide_index=True, width="stretch",
        )
