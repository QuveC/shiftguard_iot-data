import streamlit as st

import ui
from profiles import CONSENT, valid_name

ui.page("Settings", "New users, data export, and data deletion. All data is stored only on this laptop.")

store, profiles = ui.store(), ui.profiles()

left, right = st.columns(2, gap="large")
with left:
    st.markdown("#### New user")
    name = st.text_input("User name or ID", max_chars=32, placeholder="e.g. Budi", key="atur_nama")
    st.caption(CONSENT)
    agree = st.checkbox("I have read the above and agree to the data being stored.", key="atur_setuju")
    if st.button("Create user", type="primary", disabled=not (agree and name), key="atur_buat"):
        if not valid_name(name):
            st.error("Names may only contain letters, numbers, underscores, or hyphens.")
        elif profiles.exists(name):
            st.warning(f"User {name} already exists.")
        else:
            profiles.create(name)
            st.session_state["pengguna"] = name
            st.success(f"User {name} created. Continue with calibration while you are fresh.")
            st.page_link("views/kalibrasi.py", label="Go to Calibration", icon=":material/tune:")

names = ui.user_names()
with right:
    st.markdown("#### My data")
    if not names:
        ui.empty("No users yet", "Create a user on the left first.")
        st.stop()
    user = st.selectbox("User", names, key="atur_pengguna")
    sessions = store.sessions(user=user)
    data = store.user_windows(user, ("live", "riwayat", "skenario", "replay"))
    readiness = store.readiness(user)
    ui.stats([("Sessions", len(sessions), "stored", None), ("Windows", len(data), "numbers per 3 seconds", None),
              ("Readiness checks", len(readiness), "stored", None)], columns=3)
    a, b = st.columns(2)
    a.download_button("Export my data (CSV)", data.to_csv(index=False).encode("utf-8"), f"shiftguard_{user}.csv", "text/csv",
                      icon=":material/download:", width="stretch")
    b.download_button("Export readiness checks (CSV)", readiness.to_csv(index=False).encode("utf-8"),
                      f"shiftguard_{user}_kesiapan.csv", "text/csv", icon=":material/download:", width="stretch")

    st.markdown("#### Delete my data")
    st.write(f"Deletes all sessions, windows, events, readiness checks, and the profile of {user}. This cannot be undone.")
    confirm = st.text_input(f"Type {user} to confirm", key=f"hapus_{user}")
    if st.button(f"Delete all data of {user}", disabled=confirm != user, icon=":material/delete:"):
        count = store.delete_user(user)
        profiles.delete(user)
        st.success(f"Data of {user} deleted ({count} sessions).")
