import pandas as pd
import streamlit as st

import ui
import charts
from summary import event_text

ui.page("Riwayat")

session = ui.pick_session("sesi_riwayat")
if ui.simulated(session):
    ui.banner()
windows = ui.store().windows(session["id"])
events = ui.store().events(session["id"])

if windows.empty:
    st.info("Sesi ini belum punya data jendela.")
    st.stop()

st.caption(f"Sesi #{session['id']} · {session['user']} · {len(windows)} jendela · mulai {str(session['started_at'])[:19].replace('T', ' ')}")
st.plotly_chart(charts.session_figure(windows), width="stretch")

st.subheader("Daftar kejadian")
shown = events[~events["type"].isin(["mulai_sesi", "selesai_sesi"])]
if shown.empty:
    st.write("Tidak ada kejadian di sesi ini.")
else:
    table = pd.DataFrame({
        "Waktu": shown["ts"].str[11:19],
        "Kejadian": [event_text(kind, detail) for kind, detail in zip(shown["type"], shown["detail"])],
    })
    st.dataframe(table, hide_index=True, width="stretch")

alerts = windows[(windows["state"] > 0) & windows["reason"].notna()]
if not alerts.empty:
    st.subheader("Alasan peringatan")
    st.dataframe(
        pd.DataFrame({"Waktu": alerts["ts"].str[11:19], "Status": alerts["state"].map(ui.STATES), "Alasan": alerts["reason"]}),
        hide_index=True, width="stretch",
    )
