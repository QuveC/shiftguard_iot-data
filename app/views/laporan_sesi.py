import pandas as pd
import streamlit as st

import charts
import ui
from summary import session_summary

ui.page("Laporan Sesi", "Ringkasan satu sesi: durasi, waktu di tiap status, episode BAHAYA, waktu respons, dan rekomendasi istirahat.")

session = ui.pick_session("sesi_laporan")
if ui.simulated(session):
    ui.banner()
cfg = ui.config()
windows = ui.store().windows(session["id"])
events = ui.store().events(session["id"])

if windows.empty:
    ui.empty("Sesi ini belum punya data", "Jendela 3 detik pertama belum tercatat. Pilih sesi lain di sidebar.")
    st.stop()

s = session_summary(session, windows, events, cfg)
st.caption(f"Sesi #{s['sesi']} · {s['pengguna']} · mulai {str(s['mulai'])[:19].replace('T', ' ')}")
ui.stats([
    ("Durasi", f"{s['durasi_menit']:.0f} menit", "lama sesi", None),
    ("Episode BAHAYA", s["episode_bahaya"], "masuk BAHAYA", ui.COLORS[2]),
    ("Pertama kali LELAH", "-" if s["lelah_pertama_menit"] is None else f"menit ke-{s['lelah_pertama_menit']:.0f}", "sejak mulai", ui.COLORS[1]),
    ("Waktu respons", "-" if not s["waktu_respons_detik"] else f"{s['waktu_respons_detik']['rata_rata']:.1f} dtk",
     "rata-rata uji kesadaran", ui.ACCENT),
])

st.markdown("#### Persentase waktu di tiap status")
st.plotly_chart(charts.share_bar(s["persen_waktu"]), width="stretch", config={"displayModeBar": False})

if s["istirahat_disarankan"]:
    ui.card("ISTIRAHAT", f"Ada {cfg['rest']['bahaya_episodes']} episode BAHAYA atau lebih dalam {cfg['rest']['window_min']} menit "
            f"(terpenuhi pukul {s['istirahat_sejak'][11:16]}). Berhenti dan istirahat dulu sebelum melanjutkan. Ini saran, aktuator tidak diubah.",
            ui.COLORS[2])
else:
    st.success("Tidak ada rekomendasi istirahat untuk sesi ini.")

st.markdown("#### Kondisi lingkungan rata-rata")
env = s["lingkungan"]
ui.stats([
    ("Suhu", ui.number(env["suhu_c"], "{:.1f}", " °C"), "rata-rata", None),
    ("Kelembapan", ui.number(env["kelembapan_persen"], "{:.0f}", "%"), "rata-rata", None),
    ("Cahaya", "-" if env["cahaya"] is None else env["cahaya"].capitalize(), "dari LDR", None),
    ("Episode menguap", s["episode_menguap"], "selama sesi", None),
])

if s["alasan_bahaya"] or s["tanda_saat_bahaya"]:
    st.markdown("#### Kenapa alarm berbunyi")
    for item in s["alasan_bahaya"]:
        st.write(f"- **{item['waktu']}** · {item['alasan']}")
    if s["tanda_saat_bahaya"]:
        st.caption("Tanda yang paling sering terlihat di jendela BAHAYA: "
                   + ", ".join(f"{name} ({count} jendela)" for name, count in s["tanda_saat_bahaya"].items()) + ".")

if s["kejadian"]:
    st.markdown("#### Kejadian")
    st.dataframe(pd.DataFrame(s["kejadian"]).rename(columns={"waktu": "Waktu", "kejadian": "Kejadian"}), hide_index=True, width="stretch")

st.markdown("#### Unduh")
export = windows.drop(columns=["session_id"]).assign(state=windows["state"].map(ui.STATES), pred=windows["pred"].map(ui.STATES))
stem = f"shiftguard_sesi_{s['sesi']}"
left, right = st.columns(2)
left.download_button("Unduh data sesi (CSV)", export.to_csv(index=False).encode("utf-8"), f"{stem}.csv", "text/csv",
                     icon=":material/download:", width="stretch")
right.download_button("Unduh grafik (PNG)", charts.session_png(windows, f"Sesi #{s['sesi']} · {s['pengguna']}"), f"{stem}.png",
                      "image/png", icon=":material/image:", width="stretch")
