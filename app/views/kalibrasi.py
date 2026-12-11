from datetime import datetime

import pandas as pd
import streamlit as st

import ui
from calibration import CHECKS, INSTRUCTION
from profiles import CONSENT, valid_name

ui.page("Kalibrasi", "Ukur mata dan posisi kepala Anda saat segar, supaya peringatan disesuaikan dengan wajah Anda.")

RULES = ui.config()["calibration"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def night(hour):
    start, end = RULES["night_hours"]
    return hour >= start or hour < end


def date_text(when):
    return f"{when.day} {MONTHS[when.month - 1]} {when.year}"


def remember(user):
    st.session_state["pengguna"] = user
    eng = ui.engine()
    if eng["running"] and eng["mode"] == "SIAGA" and not eng["simulated"] and eng["user"] != user:
        ui.send("select_user", {"user": user}, "Pilih pengguna")


def new_user(expanded):
    with st.expander("Buat pengguna baru", expanded=expanded, icon=":material/person_add:"):
        name = st.text_input("Nama atau ID pengguna", max_chars=32, placeholder="contoh: Budi", key="baru_nama")
        st.caption(CONSENT)
        agree = st.checkbox("Saya sudah membaca dan setuju data di atas disimpan.", key="baru_setuju")
        if st.button("Buat pengguna", type="primary", disabled=not (agree and name), key="baru_buat"):
            if not valid_name(name):
                st.error("Nama hanya boleh huruf, angka, garis bawah, atau tanda minus (maksimal 32 karakter).")
            elif ui.profiles().exists(name):
                st.warning(f"Pengguna {name} sudah ada. Pilih dari daftar.")
            else:
                ui.profiles().create(name)
                st.session_state["kal_pengguna"] = name
                remember(name)
                st.rerun()


def choose_user():
    names = ui.real_users()
    if not names:
        ui.empty("Belum ada pengguna", "Buat pengguna baru dulu. Persetujuan penyimpanan data ditampilkan sebelum profil dibuat.")
        new_user(True)
        return None
    current = st.session_state.get("kal_pengguna") or ui.selected_user()
    user = st.selectbox("Pengguna", names, index=names.index(current) if current in names else 0, key="kal_pengguna")
    if user != st.session_state.get("pengguna"):
        remember(user)
    new_user(False)
    return user


def profile_info(user):
    baseline = (ui.profiles().load(user) or {}).get("baseline")
    if not baseline:
        ui.empty(f"{ui.esc(user)} belum pernah dikalibrasi", "Lakukan kalibrasi sekarang saat kondisi segar sebelum memulai sesi.")
        return
    when = pd.Timestamp(baseline["calibrated_at"]).to_pydatetime()
    days = (datetime.now() - when).days
    ui.stats([
        ("Bukaan mata (EAR)", f"{baseline['ear']:.3f}", "patokan mata terbuka", ui.ACCENT),
        ("Posisi kepala", f"{baseline['pitch']:.3f}", "patokan kepala tegak", ui.ACCENT),
        ("Dikalibrasi", date_text(when), f"pukul {when:%H.%M} · {days} hari lalu", None),
    ], columns=3)
    if not baseline.get("dkal"):
        st.caption("Pola mata 30 detik belum tersimpan di profil. Cek Kesiapan membutuhkannya, jadi ulangi kalibrasi.")
    if days > RULES["stale_days"]:
        st.warning(f"Kalibrasi sudah {days} hari. Sebaiknya kalibrasi ulang saat kondisi segar.")
    if night(when.hour):
        st.warning("Kalibrasi terakhir dilakukan malam hari. Sebaiknya kalibrasi saat kondisi segar.")


def blocked(eng):
    if not eng["running"]:
        return "Engine belum berjalan. " + ui.ENGINE_HINT
    if eng["simulated"]:
        return "Simulator tidak memakai kamera. Jalankan `python python/engine.py` untuk kalibrasi sungguhan."
    if eng["mode"] != "SIAGA":
        return "Engine sedang sibuk. Hentikan sesi atau tunggu cek selesai, lalu kalibrasi."
    if not eng["camera"]:
        return "Kamera terputus. Sambungkan kamera dulu."
    return None


@st.fragment(run_every=1)
def panel(user):
    eng = ui.engine()
    detail = eng["detail"] or {}
    run = detail.get("calibration") if eng["mode"] == "KALIBRASI" else None
    if run:
        st.markdown(f'<div class="sg-big">{ui.esc(run["instruction"])}</div>', unsafe_allow_html=True)
        if run["countdown"]:
            st.markdown(f'<div style="margin:10px 0"><span class="sg-count">{run["countdown"]}</span>'
                        f'<span style="font-size:1.2rem;margin-left:12px">mulai mengukur</span></div>', unsafe_allow_html=True)
        else:
            st.markdown(f"**{run['message']}**")
        st.progress(run["progress"], text=f"Sisa sekitar {run['remaining_s']:.0f} detik · percobaan {run['attempt']}/{run['max_attempts']}")
        if run["reason"] and run["attempt"] > 1:
            st.warning(f"Kalibrasi diulang: {run['reason']}")
        ui.checks(run["checks"])
        if st.button("Batalkan kalibrasi", key="kal_batal", icon=":material/close:"):
            ui.send("cancel_calibration", {}, "Batalkan kalibrasi")
        return
    last = detail.get("last_calibration") or {}
    if eng["running"] and user and last.get("user") == user and last.get("ts") and ui.age_s(last["ts"]) < 900:
        if last["ok"]:
            st.success(f"Kalibrasi {user} berhasil dan disimpan ke profil. Sesi bisa langsung dimulai.")
            if st.button("Mulai sesi", type="primary", key="kal_mulai_sesi", icon=":material/play_arrow:", width="stretch",
                         disabled=eng["mode"] != "SIAGA"):
                ui.send("start_session", {"user": user}, "Mulai sesi")
            return
        st.error(f"Kalibrasi gagal: {last['reason']}. Perbaiki posisi atau cahaya, lalu coba lagi.")
    st.markdown(f'<div class="sg-big">{INSTRUCTION}</div>', unsafe_allow_html=True)
    st.markdown(
        "1. Hitung mundur 3 detik, wajah harus terlihat di tengah.\n"
        "2. Bukaan mata dan posisi kepala diukur selama 3 detik.\n"
        "3. Pola mata normal diukur sekitar 30 detik.\n\n"
        "Selama kalibrasi kualitasnya dicek. Kalau ada yang tidak memenuhi, kalibrasi diulang dengan alasan yang jelas."
    )
    ui.checks([{"nama": name, "status": "na", "teks": "Dicek selama kalibrasi"} for _, name in CHECKS])
    if night(datetime.now().hour):
        st.info("Sekarang malam hari. Sebaiknya kalibrasi saat kondisi segar, misalnya sebelum shift dimulai.")
    reason = blocked(eng) if user else "Pilih atau buat pengguna dulu."
    if st.button("Mulai kalibrasi", type="primary", key="kal_mulai", icon=":material/tune:", width="stretch", disabled=reason is not None):
        ui.send("calibrate", {"user": user}, "Mulai kalibrasi")
    if reason:
        st.caption(reason)


top_left, top_right = st.columns([1, 2], gap="large")
with top_left:
    chosen = choose_user()
with top_right:
    if chosen:
        profile_info(chosen)

left, right = st.columns([1.1, 1], gap="large")
with left:
    ui.live_video()
with right:
    panel(chosen)
