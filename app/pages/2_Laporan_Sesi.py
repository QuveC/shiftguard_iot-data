import pandas as pd
import streamlit as st

import ui
import charts
from summary import session_summary

ui.page("Laporan Sesi")

session = ui.pick_session("sesi_laporan")
if ui.simulated(session):
    ui.banner()
cfg = ui.config()
windows = ui.store().windows(session["id"])
events = ui.store().events(session["id"])
s = session_summary(session, windows, events, cfg)

if windows.empty:
    st.info("Sesi ini belum punya data jendela.")
    st.stop()

st.caption(f"Sesi #{s['sesi']} · {s['pengguna']} · mulai {str(s['mulai'])[:19].replace('T', ' ')}")
a, b, c, d = st.columns(4)
a.metric("Durasi", f"{s['durasi_menit']:.0f} menit")
b.metric("Episode BAHAYA", s["episode_bahaya"])
c.metric("Pertama kali LELAH", "-" if s["lelah_pertama_menit"] is None else f"menit ke-{s['lelah_pertama_menit']:.0f}")
d.metric("Waktu respons rata-rata", "-" if not s["waktu_respons_detik"] else f"{s['waktu_respons_detik']['rata_rata']:.1f} detik")

st.subheader("Persentase waktu di tiap status")
st.plotly_chart(charts.share_bar(s["persen_waktu"]), width="stretch", config={"displayModeBar": False})

if s["istirahat_disarankan"]:
    st.error(
        f"Rekomendasi istirahat: ada {cfg['rest']['bahaya_episodes']} episode BAHAYA atau lebih dalam "
        f"{cfg['rest']['window_min']} menit (terpenuhi pukul {s['istirahat_sejak'][11:16]}). "
        "Berhenti dan istirahat dulu sebelum melanjutkan. Ini saran, aktuator tidak diubah."
    )
else:
    st.success("Tidak ada rekomendasi istirahat untuk sesi ini.")

st.subheader("Kondisi lingkungan rata-rata")
env = s["lingkungan"]
e, f, g, h = st.columns(4)
e.metric("Suhu", ui.number(env["suhu_c"], "{:.1f}", " °C"))
f.metric("Kelembapan", ui.number(env["kelembapan_persen"], "{:.0f}", "%"))
g.metric("Cahaya", "-" if env["cahaya"] is None else env["cahaya"].capitalize())
h.metric("Episode menguap", s["episode_menguap"])

if s["alasan_bahaya"] or s["tanda_saat_bahaya"]:
    st.subheader("Kenapa alarm berbunyi")
    for item in s["alasan_bahaya"]:
        st.write(f"- **{item['waktu']}** · {item['alasan']}")
    if s["tanda_saat_bahaya"]:
        st.caption("Tanda yang paling sering terlihat di jendela BAHAYA: "
                   + ", ".join(f"{name} ({count} jendela)" for name, count in s["tanda_saat_bahaya"].items()) + ".")

if s["kejadian"]:
    st.subheader("Kejadian")
    st.dataframe(pd.DataFrame(s["kejadian"]).rename(columns={"waktu": "Waktu", "kejadian": "Kejadian"}), hide_index=True, width="stretch")

st.subheader("Unduh")
export = windows.drop(columns=["session_id"]).assign(state=windows["state"].map(ui.STATES), pred=windows["pred"].map(ui.STATES))
stem = f"shiftguard_sesi_{s['sesi']}"
left, right = st.columns(2)
left.download_button("Unduh data sesi (CSV)", export.to_csv(index=False).encode("utf-8"), f"{stem}.csv", "text/csv")
right.download_button("Unduh grafik (PNG)", charts.session_png(windows, f"Sesi #{s['sesi']} · {s['pengguna']}"), f"{stem}.png", "image/png")
