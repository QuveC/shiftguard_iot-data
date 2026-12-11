from datetime import datetime

import pandas as pd
import streamlit as st

import charts
import patterns
import ui

ui.page("My Drowsiness Pattern", "When and under which conditions you are most at risk, computed from your usage history and always divided by usage time.")

cfg = ui.config()
user = ui.pick_user("pengguna_pola")
minimum = cfg["patterns"]["min_minutes"]


@st.cache_data(ttl=30, show_spinner=False)
def load(user):
    frame = ui.store().user_windows(user, ("live", "riwayat"))
    return patterns.prepare(frame, cfg), bool((frame["mode"] == "riwayat").any()) if not frame.empty else False


prepared, simulated = load(user)
if prepared.empty:
    ui.empty(f"No history for {ui.esc(user)} yet",
             "This page uses real usage history over several days. For a demo: "
             f"<code>python python/simulator.py --mode riwayat --user {ui.esc(user)}</code>.",
             [("views/live.py", "Go to Live", ":material/videocam:")])
    st.stop()
if simulated:
    ui.banner("SIMULATED DATA")

hours = prepared["menit"].sum() / 60
ui.stats([
    ("Total usage", f"{hours:.1f} h", "from history", None),
    ("Sessions", prepared["session_id"].nunique(), "live and history", None),
    (f"{ui.STATES[2]} per hour", f"{patterns.overall_rate(prepared):.2f}", "episodes per hour of use", ui.COLORS[2]),
    (f"{ui.STATES[1]} time", f"{100 * prepared['menit_lelah'].sum() / prepared['menit'].sum():.0f}%", "of all usage", ui.COLORS[1]),
])

headline = patterns.headline(prepared, cfg)
if headline:
    ui.card("Your pattern", headline, ui.PURPLE, small=True)
else:
    st.info("Not enough data yet to identify risky hours or durations.")

latest = ui.store().sessions(user=user, modes=("live",))
active = latest[latest["ended_at"].isna()].head(1)
if not active.empty:
    elapsed = (datetime.now() - pd.Timestamp(active.iloc[0]["started_at"]).to_pydatetime()).total_seconds() / 60
    for message in patterns.reminder(prepared, cfg, datetime.now(), elapsed):
        st.warning(message)

st.caption(f"Groups with less than {minimum} minutes of data are marked \"not enough data\" and are not interpreted.")
st.markdown("#### Risk by hour and day")
rate, minutes = patterns.heatmap(prepared, minimum)
st.plotly_chart(charts.heatmap_figure(rate, minutes, patterns.WEEKDAYS), width="stretch")
st.caption(f"Empty cells mean not enough data (less than {minimum} minutes in that hour and day).")

measures = [f"{ui.STATES[2]} episodes per hour", f"Percent of time {ui.STATES[1]}"]
measure = st.radio("Measure", measures, horizontal=True)
column = "bahaya_per_jam" if measure == measures[0] else "persen_lelah"
first, second = st.columns(2, gap="large")
groups = (("durasi", "Time worked in the session"), ("suhu", "Temperature group"), ("cahaya", "Light group"))
for index, (key, title) in enumerate(groups):
    target = first if index % 2 == 0 else second
    table = patterns.risk(prepared, key, minimum)
    target.plotly_chart(charts.group_bars(table, key, column, f"{title} · {measure}"), width="stretch", config={"displayModeBar": False})

st.markdown("#### Awareness test response time")
trend = patterns.response_trend(ui.store().user_events(user, ("live", "riwayat"), ("uji_lulus",)))
if trend.empty:
    st.caption("No awareness test has been passed yet.")
else:
    average = (trend["rata_rata"] * trend["jumlah"]).sum() / trend["jumlah"].sum()
    ui.stats([("Average response time", f"{average:.1f} s", f"from {int(trend['jumlah'].sum())} awareness tests", ui.ACCENT)], columns=3)
    st.plotly_chart(charts.response_figure(trend), width="stretch", config={"displayModeBar": False})
    st.caption("The longer the response time, the harder it is to become fully alert after the alarm goes off.")

st.warning(
    "This is a pattern of association in your personal data, not proof of cause and effect. Hour, light, and temperature are related: "
    "nights are usually also darker and colder."
)
