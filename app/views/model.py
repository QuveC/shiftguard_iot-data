import json

import pandas as pd
import streamlit as st

import settings
import ui

ui.page("Model", "Evidence of the ML model training, straight from the app: cross-person validation metrics, charts, and limitations.")

cfg = ui.config()
model_path = settings.resolve(cfg["model"]["path"])
reports = settings.resolve(cfg["model"]["reports"])
card_path = settings.resolve(cfg["model"]["card"])
FIGURE_TITLES = {
    "confusion_matrix": "Confusion matrix (cross-person validation)",
    "perbandingan_model": "Model comparison",
    "permutation_importance": "Most influential features (permutation importance)",
    "ablation_fitur": "Feature ablation",
    "efek_smoothing": "Effect of voting smoothing",
    "kalibrasi_probabilitas": "Probability calibration",
    "distribusi_fitur": "Feature distribution per class",
}


def title(path):
    return FIGURE_TITLES.get(path.stem, path.stem.replace("_", " ").capitalize())


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


if not model_path.is_file():
    ui.empty("No model yet", f"The file <code>{model_path.relative_to(settings.ROOT).as_posix()}</code> was not found. "
             "Train it with <code>python python/train.py --data data/dataset_v2.csv</code>.")
    st.stop()

card = load_json(card_path) if card_path.is_file() else None
if card:
    metrics = card["validasi"]["metrik"]
    ui.stats([
        ("Model", card.get("model", "-"), f"version {card.get('versi', '-')}", ui.ACCENT),
        ("Macro F1", f"{metrics['f1_macro']:.2f}", "cross-person validation", ui.COLORS[0]),
        (f"{ui.STATES[2]} recall", f"{metrics['recall_bahaya']:.2f}", f"{ui.STATES[2]} windows caught", ui.COLORS[2]),
        ("Accuracy", f"{metrics['accuracy']:.2f}", "cross-person validation", None),
        ("Training data", card["dataset"]["baris"], f"{len(card['dataset']['subjek'])} subjects", None),
    ])
    st.caption(f"Validation scheme: {card['validasi']['skema']}.")
    if card.get("batasan"):
        st.markdown("#### Limitations")
        st.markdown("\n".join(f"- {item}" for item in card["batasan"]))
else:
    st.success(f"Model found: `{model_path.relative_to(settings.ROOT).as_posix()}`")

figures = sorted((reports / "figures").glob("*.png")) if (reports / "figures").is_dir() else []
files = sorted(p for p in reports.glob("*") if p.is_file()) if reports.is_dir() else []
if not figures and not files:
    ui.empty("No training results yet", "The contents of the <code>reports/</code> folder appear here automatically after the model is trained.")
    st.stop()

if figures:
    st.markdown("#### Charts")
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
    with st.expander("Full model card (JSON)", icon=":material/badge:"):
        st.json(card, expanded=1)
