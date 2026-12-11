import json

import pandas as pd
import streamlit as st

import settings
import ui

ui.page("Model", "Bukti pelatihan model ML langsung dari aplikasi: metrik validasi lintas orang, grafik, dan batasan.")

cfg = ui.config()
model_path = settings.resolve(cfg["model"]["path"])
reports = settings.resolve(cfg["model"]["reports"])
card_path = settings.resolve(cfg["model"]["card"])
FIGURE_TITLES = {
    "confusion_matrix": "Confusion matrix (validasi lintas orang)",
    "perbandingan_model": "Perbandingan model",
    "permutation_importance": "Fitur paling berpengaruh (permutation importance)",
    "ablation_fitur": "Ablation fitur",
    "efek_smoothing": "Efek smoothing voting",
    "kalibrasi_probabilitas": "Kalibrasi probabilitas",
    "distribusi_fitur": "Sebaran fitur per kelas",
}


def title(path):
    return FIGURE_TITLES.get(path.stem, path.stem.replace("_", " ").capitalize())


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


if not model_path.is_file():
    ui.empty("Model belum ada", f"File <code>{model_path.relative_to(settings.ROOT).as_posix()}</code> belum ditemukan. "
             "Latih dengan <code>python python/train.py --data data/dataset_v2.csv</code>.")
    st.stop()

card = load_json(card_path) if card_path.is_file() else None
if card:
    metrics = card["validasi"]["metrik"]
    ui.stats([
        ("Model", card.get("model", "-"), f"versi {card.get('versi', '-')}", ui.ACCENT),
        ("F1 makro", f"{metrics['f1_macro']:.2f}", "validasi lintas orang", ui.COLORS[0]),
        ("Recall BAHAYA", f"{metrics['recall_bahaya']:.2f}", "BAHAYA yang tertangkap", ui.COLORS[2]),
        ("Akurasi", f"{metrics['accuracy']:.2f}", "validasi lintas orang", None),
        ("Data latih", card["dataset"]["baris"], f"{len(card['dataset']['subjek'])} subjek", None),
    ])
    st.caption(f"Skema validasi: {card['validasi']['skema']}.")
    if card.get("batasan"):
        st.markdown("#### Batasan")
        st.markdown("\n".join(f"- {item}" for item in card["batasan"]))
else:
    st.success(f"Model ditemukan: `{model_path.relative_to(settings.ROOT).as_posix()}`")

figures = sorted((reports / "figures").glob("*.png")) if (reports / "figures").is_dir() else []
files = sorted(p for p in reports.glob("*") if p.is_file()) if reports.is_dir() else []
if not figures and not files:
    ui.empty("Belum ada hasil training", "Isi folder <code>reports/</code> tampil otomatis di sini setelah model dilatih.")
    st.stop()

if figures:
    st.markdown("#### Grafik")
    columns = st.columns(2, gap="large")
    for index, path in enumerate(figures):
        with columns[index % 2]:
            st.markdown(f"**{title(path)}**")
            st.image(str(path), width="stretch")

for path in files:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        st.markdown(f"#### {title(path)}")
        st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
    elif suffix == ".json":
        with st.expander(title(path), icon=":material/data_object:"):
            st.json(load_json(path), expanded=1)
    elif suffix in (".md", ".txt"):
        with st.expander(title(path), icon=":material/description:"):
            st.markdown(path.read_text(encoding="utf-8"))

if card:
    with st.expander("Model card lengkap (JSON)", icon=":material/badge:"):
        st.json(card, expanded=1)
