import json

import pandas as pd
import streamlit as st

import ui
import settings

ui.page("Model")

cfg = ui.config()
model_path = settings.resolve(cfg["model"]["path"])
reports = settings.resolve(cfg["model"]["reports"])
card_path = settings.resolve(cfg["model"]["card"])

st.markdown(
    "Status di ShiftGuard diputuskan oleh model ML dari fitur wajah per jendela 3 detik, ditambah suhu, kelembapan, dan cahaya. "
    "Halaman ini menampilkan bukti pelatihan model dari folder `reports/`."
)
if model_path.is_file():
    st.success(f"Model ditemukan: `{model_path.relative_to(settings.ROOT).as_posix()}`")
else:
    st.warning(f"Model belum ada: `{model_path.relative_to(settings.ROOT).as_posix()}`. Engine dan simulator mode replay butuh file ini.")

files = sorted(p for p in reports.glob("*") if p.is_file()) if reports.is_dir() else []
if not files:
    st.info("Belum ada hasil training di folder `reports/`. Isinya tampil otomatis di sini setelah model dilatih.")
    st.stop()


def title(path):
    return path.stem.replace("_", " ").capitalize()


if card_path.is_file():
    st.subheader("Model card")
    with open(card_path, encoding="utf-8") as file:
        st.json(json.load(file), expanded=1)

for path in files:
    if path == card_path:
        continue
    suffix = path.suffix.lower()
    if suffix in (".png", ".jpg", ".jpeg", ".svg"):
        st.subheader(title(path))
        st.image(str(path))
    elif suffix == ".csv":
        st.subheader(title(path))
        st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
    elif suffix == ".json":
        st.subheader(title(path))
        with open(path, encoding="utf-8") as file:
            st.json(json.load(file), expanded=1)
    elif suffix in (".md", ".txt"):
        st.subheader(title(path))
        st.markdown(path.read_text(encoding="utf-8"))
