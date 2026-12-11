import json

import streamlit as st
from dotenv import load_dotenv

import patterns
import settings
import ui
from assistant import PROVIDERS, answer, build_context
from summary import session_summary

ui.page("Assistant", "Questions and answers about a session, based only on number summaries computed from the database.")
load_dotenv(settings.ROOT / ".env")

EXAMPLES = ["Why did the alarm go off?", "When did I start getting drowsy?", "What should I do?"]
NOTES = {
    PROVIDERS[0]: "Answers are built from templates, no internet needed.",
    PROVIDERS[1]: "Needs internet and `GEMINI_API_KEY` in the `.env` file. While the laptop is on the camera WiFi there is no internet, so answers fall back to the template.",
    PROVIDERS[2]: "Needs Ollama running on this laptop (`ollama serve`) with a downloaded model. No internet needed.",
}


@st.cache_data(ttl=600, show_spinner="Preparing the answer...")
def respond(question, context_json, provider):
    return answer(question, json.loads(context_json), provider, ui.config()["assistant"])


cfg = ui.config()
session = ui.pick_session("sesi_asisten")
if ui.simulated(session):
    ui.banner()
provider = st.sidebar.radio("Answer provider", PROVIDERS, key="penyedia")
st.sidebar.caption(NOTES[provider])

st.caption(
    "Every number in an LLM answer is checked against the session data; if a number is not in the data, the answer is replaced by the template. "
    "The assistant never controls the actuators."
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
question = st.text_input("Question", key="pertanyaan", placeholder="Write a question about this session")

if question:
    text, source = respond(question, json.dumps(context, ensure_ascii=False, sort_keys=True), provider)
    with st.container(border=True):
        st.markdown(text)
    st.caption(f"Answer source: {source}")
    with st.expander("Data used to answer (JSON)", icon=":material/data_object:"):
        st.json(context)
