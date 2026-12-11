import streamlit as st

import ui
from profiles import CONSENT, valid_name

ui.page("Pengaturan dan Data Saya")

store, profiles = ui.store(), ui.profiles()

st.subheader("Pengguna baru")
name = st.text_input("Nama atau ID pengguna", max_chars=32, placeholder="contoh: Budi")
st.info(CONSENT)
agree = st.checkbox("Saya sudah membaca dan setuju data di atas disimpan.")
if st.button("Buat pengguna", type="primary", disabled=not (agree and name)):
    if not valid_name(name):
        st.error("Nama hanya boleh huruf, angka, garis bawah, atau tanda minus.")
    elif profiles.exists(name):
        st.warning(f"Pengguna {name} sudah ada.")
    else:
        profiles.create(name)
        st.success(f"Pengguna {name} dibuat. Kalibrasi baseline saat kondisi segar dengan `python python/engine.py --user {name}`.")

names = ui.user_names()
if not names:
    st.stop()

st.subheader("Data saya")
user = st.selectbox("Pengguna", names)
sessions = store.sessions(user=user)
data = store.user_windows(user, ("live", "riwayat", "skenario", "replay"))
readiness = store.readiness(user)
st.write(f"{len(sessions)} sesi, {len(data)} jendela, {len(readiness)} cek kesiapan tersimpan untuk {user}.")
left, right = st.columns(2)
left.download_button("Ekspor data saya (CSV)", data.to_csv(index=False).encode("utf-8"), f"shiftguard_{user}.csv", "text/csv")
right.download_button("Ekspor riwayat cek kesiapan (CSV)", readiness.to_csv(index=False).encode("utf-8"),
                      f"shiftguard_{user}_kesiapan.csv", "text/csv")

st.subheader("Hapus data saya")
st.write(f"Menghapus semua sesi, jendela, kejadian, cek kesiapan, dan profil {user}. Tindakan ini tidak bisa dibatalkan.")
confirm = st.text_input(f"Ketik {user} untuk konfirmasi", key=f"hapus_{user}")
if st.button(f"Hapus semua data {user}", disabled=confirm != user):
    count = store.delete_user(user)
    profiles.delete(user)
    st.success(f"Data {user} dihapus ({count} sesi).")
