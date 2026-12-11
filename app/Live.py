import streamlit as st

import ui

st.navigation([st.Page(path, title=title, icon=icon, default=index == 0) for index, (path, title, icon) in enumerate(ui.PAGES)]).run()
