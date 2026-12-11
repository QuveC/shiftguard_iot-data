import streamlit as st

import ui
from profiles import CONSENT, valid_name

ui.page("Pengaturan", "Pengguna baru, ekspor data, dan hapus data. Semua data hanya disimpan di laptop ini.")

store, profiles = ui.store(), ui.profiles()

left, right = st.columns(2, gap="large")
with left:
    st.markdown("#### Pengguna baru")
    name = st.text_input("Nama atau ID pengguna", max_chars=32, placeholder="contoh: Budi", key="atur_nama")
    st.caption(CONSENT)
    agree = st.checkbox("Saya sudah membaca dan setuju data di atas disimpan.", key="atur_setuju")
    if st.button("Buat pengguna", type="primary", disabled=not (agree and name), key="atur_buat"):
        if not valid_name(name):
            st.error("Nama hanya boleh huruf, angka, garis bawah, atau tanda minus.")
        elif profiles.exists(name):
            st.warning(f"Pengguna {name} sudah ada.")
        else:
            profiles.create(name)
            st.session_state["pengguna"] = name
            st.success(f"Pengguna {name} dibuat. Lanjutkan dengan kalibrasi saat kondisi segar.")
            st.page_link("views/kalibrasi.py", label="Ke Kalibrasi", icon=":material/tune:")

names = ui.user_names()
with right:
    st.markdown("#### Data saya")
    if not names:
        ui.empty("Belum ada pengguna", "Buat pengguna di sebelah kiri dulu.")
        st.stop()
    user = st.selectbox("Pengguna", names, key="atur_pengguna")
    sessions = store.sessions(user=user)
    data = store.user_windows(user, ("live", "riwayat", "skenario", "replay"))
    readiness = store.readiness(user)
    ui.stats([("Sesi", len(sessions), "tersimpan", None), ("Jendela", len(data), "angka per 3 detik", None),
              ("Cek kesiapan", len(readiness), "tersimpan", None)], columns=3)
    a, b = st.columns(2)
    a.download_button("Ekspor data saya (CSV)", data.to_csv(index=False).encode("utf-8"), f"shiftguard_{user}.csv", "text/csv",
                      icon=":material/download:", width="stretch")
    b.download_button("Ekspor cek kesiapan (CSV)", readiness.to_csv(index=False).encode("utf-8"),
                      f"shiftguard_{user}_kesiapan.csv", "text/csv", icon=":material/download:", width="stretch")

    st.markdown("#### Hapus data saya")
    st.write(f"Menghapus semua sesi, jendela, kejadian, cek kesiapan, dan profil {user}. Tindakan ini tidak bisa dibatalkan.")
    confirm = st.text_input(f"Ketik {user} untuk konfirmasi", key=f"hapus_{user}")
    if st.button(f"Hapus semua data {user}", disabled=confirm != user, icon=":material/delete:"):
        count = store.delete_user(user)
        profiles.delete(user)
        st.success(f"Data {user} dihapus ({count} sesi).")
