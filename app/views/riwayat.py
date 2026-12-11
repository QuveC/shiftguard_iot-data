import pandas as pd
import streamlit as st

import charts
import ui
from summary import event_text

ui.page("History", "Drowsiness probability, PERCLOS, temperature, and light over a session, with events and warning reasons.")

session = ui.pick_session("sesi_riwayat")
if ui.simulated(session):
    ui.banner()
windows = ui.store().windows(session["id"])
events = ui.store().events(session["id"])

if windows.empty:
    ui.empty("This session has no data yet", "The first 3-second window has not been recorded. Pick another session in the sidebar.")
    st.stop()

duration = (pd.Timestamp(windows["ts"].iloc[-1]) - pd.Timestamp(session["started_at"])).total_seconds() / 60
counts = windows["state"].value_counts()
ui.stats([
    ("User", session["user"], f"session #{session['id']}", None),
    ("Started", str(session["started_at"])[11:16], str(session["started_at"])[:10], None),
    ("Duration", f"{duration:.0f} min", f"{len(windows)} windows", None),
    (f"{ui.STATES[2]} windows", int(counts.get(2, 0)), "from the model", ui.COLORS[2]),
])
st.plotly_chart(charts.session_figure(windows), width="stretch")

left, right = st.columns(2, gap="large")
with left:
    st.markdown("#### Events")
    shown = events[~events["type"].isin(["mulai_sesi", "selesai_sesi"])]
    if shown.empty:
        st.caption("No events in this session.")
    else:
        st.dataframe(pd.DataFrame({
            "Time": shown["ts"].str[11:19],
            "Event": [event_text(kind, detail) for kind, detail in zip(shown["type"], shown["detail"])],
        }), hide_index=True, width="stretch")
with right:
    st.markdown("#### Warning reasons")
    alerts = windows[(windows["state"] > 0) & windows["reason"].notna()]
    if alerts.empty:
        st.caption(f"No {ui.STATES[1]} or {ui.STATES[2]} warnings in this session.")
    else:
        st.dataframe(
            pd.DataFrame({"Time": alerts["ts"].str[11:19], "State": alerts["state"].map(ui.STATES), "Reason": alerts["reason"]}),
            hide_index=True, width="stretch",
        )
