import pandas as pd
import streamlit as st

import charts
import ui
from summary import session_summary

ui.page("Session Report", f"Summary of one session: duration, time in each state, {ui.STATES[2]} episodes, response time, and rest advice.")

session = ui.pick_session("sesi_laporan")
if ui.simulated(session):
    ui.banner()
cfg = ui.config()
windows = ui.store().windows(session["id"])
events = ui.store().events(session["id"])

if windows.empty:
    ui.empty("This session has no data yet", "The first 3-second window has not been recorded. Pick another session in the sidebar.")
    st.stop()

s = session_summary(session, windows, events, cfg)
st.caption(f"Session #{s['sesi']} · {s['pengguna']} · started {str(s['mulai'])[:19].replace('T', ' ')}")
ui.stats([
    ("Duration", f"{s['durasi_menit']:.0f} min", "session length", None),
    (f"{ui.STATES[2]} episodes", s["episode_bahaya"], f"entered {ui.STATES[2]}", ui.COLORS[2]),
    (f"First {ui.STATES[1]}", "-" if s["lelah_pertama_menit"] is None else f"minute {s['lelah_pertama_menit']:.0f}", "since start", ui.COLORS[1]),
    ("Response time", "-" if not s["waktu_respons_detik"] else f"{s['waktu_respons_detik']['rata_rata']:.1f} s",
     "average awareness test", ui.ACCENT),
])

st.markdown("#### Percentage of time in each state")
st.plotly_chart(charts.share_bar(s["persen_waktu"]), width="stretch", config={"displayModeBar": False})

if s["istirahat_disarankan"]:
    ui.card("TAKE A BREAK", f"There were {cfg['rest']['bahaya_episodes']} or more {ui.STATES[2]} episodes within {cfg['rest']['window_min']} minutes "
            f"(reached at {s['istirahat_sejak'][11:16]}). Stop and rest before continuing. This is advice; the actuators are not changed.",
            ui.COLORS[2])
else:
    st.success("No rest advice for this session.")

st.markdown("#### Average environment")
env = s["lingkungan"]
ui.stats([
    ("Temperature", ui.number(env["suhu_c"], "{:.1f}", " °C"), "average", None),
    ("Humidity", ui.number(env["kelembapan_persen"], "{:.0f}", "%"), "average", None),
    ("Light", "-" if env["cahaya"] is None else ui.LIGHT.get(env["cahaya"], env["cahaya"]).capitalize(), "from LDR", None),
    ("Yawn episodes", s["episode_menguap"], "during the session", None),
])

if s["alasan_bahaya"] or s["tanda_saat_bahaya"]:
    st.markdown("#### Why the alarm went off")
    for item in s["alasan_bahaya"]:
        st.write(f"- **{item['waktu']}** · {item['alasan']}")
    if s["tanda_saat_bahaya"]:
        st.caption(f"Signs seen most often in {ui.STATES[2]} windows: "
                   + ", ".join(f"{name} ({count} windows)" for name, count in s["tanda_saat_bahaya"].items()) + ".")

if s["kejadian"]:
    st.markdown("#### Events")
    st.dataframe(pd.DataFrame(s["kejadian"]).rename(columns={"waktu": "Time", "kejadian": "Event"}), hide_index=True, width="stretch")

st.markdown("#### Download")
export = windows.drop(columns=["session_id"]).assign(state=windows["state"].map(ui.STATES), pred=windows["pred"].map(ui.STATES))
stem = f"shiftguard_sesi_{s['sesi']}"
left, right = st.columns(2)
left.download_button("Download session data (CSV)", export.to_csv(index=False).encode("utf-8"), f"{stem}.csv", "text/csv",
                     icon=":material/download:", width="stretch")
right.download_button("Download chart (PNG)", charts.session_png(windows, f"Session #{s['sesi']} · {s['pengguna']}"), f"{stem}.png",
                      "image/png", icon=":material/image:", width="stretch")
