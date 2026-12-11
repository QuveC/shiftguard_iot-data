import json

import streamlit as st
from dotenv import load_dotenv

import patterns
import settings
import ui
from assistant import PROVIDERS, answer, build_context
from summary import session_summary

ui.page("Asisten", "Tanya jawab tentang sesi, hanya dari ringkasan angka yang dihitung dari database.")
load_dotenv(settings.ROOT / ".env")

EXAMPLES = ["Kenapa tadi alarm bunyi?", "Kapan saya mulai lelah?", "Apa yang sebaiknya saya lakukan?"]
NOTES = {
    PROVIDERS[0]: "Jawaban disusun dari template, tanpa internet.",
    PROVIDERS[1]: "Butuh internet dan `GEMINI_API_KEY` di file `.env`. Saat laptop tersambung ke WiFi kamera, internet tidak ada dan jawaban kembali ke template.",
    PROVIDERS[2]: "Butuh Ollama berjalan di laptop ini (`ollama serve`) dengan model yang sudah diunduh. Tidak butuh internet.",
}


@st.cache_data(ttl=600, show_spinner="Menyusun jawaban...")
def respond(question, context_json, provider):
    return answer(question, json.loads(context_json), provider, ui.config()["assistant"])


cfg = ui.config()
session = ui.pick_session("sesi_asisten")
if ui.simulated(session):
    ui.banner()
provider = st.sidebar.radio("Penyedia jawaban", PROVIDERS, key="penyedia")
st.sidebar.caption(NOTES[provider])

st.caption(
    "Setiap angka di jawaban LLM dicek terhadap data sesi; kalau ada angka yang tidak ada di data, jawaban diganti template. "
    "Asisten tidak pernah mengendalikan aktuator."
)

windows = ui.store().windows(session["id"])
events = ui.store().events(session["id"])
summary = session_summary(session, windows, events, cfg)
history = patterns.prepare(ui.store().user_windows(session["user"], ("live", "riwayat")), cfg)
context = build_context(summary, cfg["rest"], patterns.headline(history, cfg))

columns = st.columns(len(EXAMPLES))
for column, example in zip(columns, EXAMPLES):
    if column.button(example, width="stretch", icon=":material/chat:"):
        st.session_state["pertanyaan"] = example
question = st.text_input("Pertanyaan", key="pertanyaan", placeholder="Tulis pertanyaan tentang sesi ini")

if question:
    text, source = respond(question, json.dumps(context, ensure_ascii=False, sort_keys=True), provider)
    with st.container(border=True):
        st.markdown(text)
    st.caption(f"Sumber jawaban: {source}")
    with st.expander("Data yang dipakai untuk menjawab (JSON)", icon=":material/data_object:"):
        st.json(context)
