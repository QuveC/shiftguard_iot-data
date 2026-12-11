import json
import re

import pandas as pd
import pytest

import io
import urllib.error

import assistant
from assistant import DISCLAIMER, PROVIDERS, LLMError, answer, build_context, template_answer, topic, unsupported_numbers
from summary import session_summary

QUESTIONS = ["Why did the alarm go off?", "When did I start getting drowsy?", "What should I do?", "Summarize this session"]
SESSION = {"id": 7, "user": "A", "mode": "live", "started_at": "2026-12-10T20:00:00", "ended_at": None}
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    return {float(n) for n in NUMBER.findall(text)}


@pytest.fixture
def context(cfg):
    summary = session_summary(SESSION, pd.DataFrame(), pd.DataFrame(), cfg)
    summary.update(
        durasi_menit=42.0, episode_bahaya=3, episode_menguap=4, mata_tertutup_terlama_detik=2.4, perclos_rata_persen=31.5,
        lelah_pertama_menit=12.5, bahaya_pertama_menit=20.0, istirahat_disarankan=True,
        persen_waktu={"SAFE": 60.0, "DROWSY": 32.0, "DANGER": 8.0},
        waktu_respons_detik={"rata_rata": 3.4, "terlama": 5.1},
        alasan_bahaya=[{"waktu": "20:21:05", "alasan": "DANGER probability 81% · Eyes closed 2.4 s"}],
        tanda_saat_bahaya={"long eye closure": 14, "high PERCLOS": 9},
        lingkungan={"suhu_c": 27.5, "kelembapan_persen": 64.0, "ldr": 3010.0, "cahaya": "dark"},
    )
    return build_context(summary, cfg["rest"], "Your risk is highest at 02:00–04:00.")


def test_topics():
    assert [topic(q) for q in QUESTIONS] == ["alarm", "kapan", "saran", "ringkasan"]


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_number_comes_from_context(context, question):
    answer = template_answer(question, context)
    assert numbers(answer) <= numbers(json.dumps(context, ensure_ascii=False))
    assert answer.endswith(DISCLAIMER)


def test_alarm_answer_mentions_episodes_and_reason(context):
    answer = template_answer(QUESTIONS[0], context)
    assert "3 times" in answer and "at 20:21:05" in answer and "Eyes closed 2.4 s" in answer
    assert "long eye closure (14 windows)" in answer


@pytest.mark.parametrize("question", QUESTIONS)
def test_empty_session_does_not_crash(cfg, question):
    context = build_context(session_summary(SESSION, pd.DataFrame(), pd.DataFrame(), cfg), cfg["rest"])
    assert template_answer(question, context)


ASSISTANT_CFG = {"gemini_model": "gemini-uji", "ollama_host": "http://localhost:11434", "ollama_model": "llama-uji", "timeout_s": 5}


class Reply:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_gemini_request_keeps_key_out_of_url(context):
    seen = {}

    def opener(request, timeout):
        seen.update(url=request.full_url, headers=dict(request.header_items()), body=json.loads(request.data), timeout=timeout)
        return Reply({"candidates": [{"content": {"parts": [{"text": "DANGER episodes: 3."}]}}]})

    text = assistant.ask_gemini("Why?", context, "kunci-rahasia", "gemini-uji", 7, opener)
    assert text == "DANGER episodes: 3."
    assert "kunci-rahasia" not in seen["url"] and seen["url"].endswith("/models/gemini-uji:generateContent")
    assert seen["headers"]["X-goog-api-key"] == "kunci-rahasia"
    assert "JANGAN" not in seen["body"]["system_instruction"]["parts"][0]["text"]
    assert "ONLY the numbers" in seen["body"]["system_instruction"]["parts"][0]["text"]
    assert '"episode_bahaya": 3' in seen["body"]["contents"][0]["parts"][0]["text"]


def test_ollama_request_format(context):
    seen = {}

    def opener(request, timeout):
        seen.update(url=request.full_url, body=json.loads(request.data))
        return Reply({"message": {"content": "DROWSY started at minute 12.5."}})

    assert assistant.ask_ollama("When?", context, "http://localhost:11434/", "llama-uji", 5, opener) == "DROWSY started at minute 12.5."
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert seen["body"]["stream"] is False and seen["body"]["messages"][0]["role"] == "system"


def test_network_error_becomes_llm_error(context):
    def opener(request, timeout):
        raise urllib.error.URLError("no internet")

    with pytest.raises(LLMError, match="could not connect"):
        assistant.ask_gemini("Why?", context, "k", "m", 1, opener)


def test_numbers_not_in_data_are_detected(context):
    assert unsupported_numbers("There were 3 DANGER episodes, PERCLOS 31.5% and 32% DROWSY.", context) == []
    assert unsupported_numbers("Eyes closed 2 seconds at 20:21.", context) == []
    assert unsupported_numbers("Anda tidur 11 jam dan suhu 35 derajat.", context) == [11.0, 35.0]


def test_template_provider_never_calls_llm(context):
    def ask(*args):
        raise AssertionError("LLM tidak boleh dipanggil")

    text, source = answer(QUESTIONS[0], context, PROVIDERS[0], ASSISTANT_CFG, env={}, ask=ask)
    assert source == "Offline template" and text == template_answer(QUESTIONS[0], context)


def test_missing_gemini_key_falls_back_to_template(context):
    text, source = answer(QUESTIONS[0], context, PROVIDERS[1], ASSISTANT_CFG, env={})
    assert text == template_answer(QUESTIONS[0], context) and "GEMINI_API_KEY" in source


def test_offline_llm_falls_back_to_template(context):
    def ask(*args):
        raise LLMError("could not connect")

    text, source = answer(QUESTIONS[1], context, PROVIDERS[2], ASSISTANT_CFG, env={}, ask=ask)
    assert text == template_answer(QUESTIONS[1], context) and "could not connect" in source


def test_llm_answer_with_invented_number_is_rejected(context):
    text, source = answer(QUESTIONS[0], context, PROVIDERS[1], ASSISTANT_CFG, env={"GEMINI_API_KEY": "k"},
                          ask=lambda *args: "Alarm bunyi karena Anda mengantuk 45 menit.")
    assert text == template_answer(QUESTIONS[0], context) and "45" in source


def test_valid_llm_answer_is_used(context):
    seen = {}

    def ask(question, ctx, key, model, timeout):
        seen.update(key=key, model=model, timeout=timeout)
        return "The alarm sounded 3 times. The last one was at 20:21:05 because the eyes were closed for 2.4 seconds."

    text, source = answer(QUESTIONS[0], context, PROVIDERS[1], ASSISTANT_CFG, env={"GEMINI_API_KEY": " k "}, ask=ask)
    assert text.startswith("The alarm sounded 3 times") and source == "Gemini (gemini-uji)"
    assert seen == {"key": "k", "model": "gemini-uji", "timeout": 5}
