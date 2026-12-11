import json
import os
import re
import urllib.error
import urllib.request

DISCLAIMER = "ShiftGuard is a helper tool, not a replacement for enough sleep and rest."

TOPICS = (
    ("alarm", re.compile(r"why|alarm|sound|buzzer|danger", re.I)),
    ("kapan", re.compile(r"when|start(ed)? getting drowsy|what time|which minute", re.I)),
    ("saran", re.compile(r"what should|advice|should|do|rest|break", re.I)),
)


def build_context(summary, rest_rule, headline=None):
    return {
        "ringkasan_sesi": summary,
        "aturan_istirahat": {"episode_bahaya": rest_rule["bahaya_episodes"], "dalam_menit": rest_rule["window_min"]},
        "pola_pribadi": headline,
    }


def topic(question):
    for name, pattern in TOPICS:
        if pattern.search(question or ""):
            return name
    return "ringkasan"


def fmt(value, unit=""):
    if value is None:
        return "not recorded"
    text = f"{value:g}" if isinstance(value, (int, float)) else str(value)
    return f"{text}{unit}"


def answer_alarm(s):
    if not s["episode_bahaya"]:
        return "In this session the model never decided DANGER, so the buzzer did not sound."
    lines = [f"The buzzer sounded because the model decided the DANGER status {s['episode_bahaya']} times."]
    if s["alasan_bahaya"]:
        last = s["alasan_bahaya"][-1]
        lines.append(f"The last one was at {last['waktu']}: {last['alasan']}.")
    if s["tanda_saat_bahaya"]:
        signs = ", ".join(f"{name} ({count} windows)" for name, count in s["tanda_saat_bahaya"].items())
        lines.append(f"The signs seen most often during DANGER: {signs}.")
    lines.append(
        f"The longest eye closure in one window was {fmt(s['mata_tertutup_terlama_detik'], ' seconds')}, "
        f"the session's average PERCLOS was {fmt(s['perclos_rata_persen'], '%')}."
    )
    if s["waktu_respons_detik"]:
        lines.append(f"The average response time until passing the awareness test was {fmt(s['waktu_respons_detik']['rata_rata'], ' seconds')}.")
    return " ".join(lines)


def answer_when(s):
    lines = []
    if s["lelah_pertama_menit"] is None:
        lines.append("The DROWSY status did not appear in this session.")
    else:
        lines.append(f"The DROWSY status first appeared at minute {fmt(s['lelah_pertama_menit'])} since the session started.")
    if s["bahaya_pertama_menit"] is not None:
        lines.append(f"The DANGER status first appeared at minute {fmt(s['bahaya_pertama_menit'])}.")
    return " ".join(lines)


def answer_advice(s, rule, headline):
    p = s["persen_waktu"]
    lines = []
    if s["istirahat_disarankan"]:
        lines.append(
            f"Stop and take a rest first. There were {rule['episode_bahaya']} DANGER episodes or more "
            f"within {rule['dalam_menit']} minutes in this session."
        )
    elif p["DROWSY"] or p["DANGER"]:
        lines.append(
            f"You were in the DROWSY status {fmt(p['DROWSY'], '%')} and DANGER {fmt(p['DANGER'], '%')} of the session time. "
            "Plan a rest before continuing."
        )
    else:
        lines.append(f"This session was safe (SAFE {fmt(p['SAFE'], '%')}). Keep resting on schedule.")
    if s["lingkungan"]["cahaya"] == "gelap":
        lines.append("The room was recorded as dark, and dark conditions increase the risk of drowsiness.")
    if headline:
        lines.append(f"From your history: {headline}")
    return " ".join(lines)


def answer_summary(s):
    p = s["persen_waktu"]
    env = s["lingkungan"]
    return (
        f"Session {s['sesi']} belonging to {s['pengguna']} lasted {fmt(s['durasi_menit'], ' minutes')}. "
        f"Time in each status: SAFE {fmt(p['SAFE'], '%')}, DROWSY {fmt(p['DROWSY'], '%')}, DANGER {fmt(p['DANGER'], '%')}. "
        f"DANGER episodes {s['episode_bahaya']}, yawn episodes {s['episode_menguap']}. "
        f"Average temperature {fmt(env['suhu_c'], ' °C')}, humidity {fmt(env['kelembapan_persen'], '%')}, light {fmt(env['cahaya'])}."
    )


def template_answer(question, context):
    summary, headline = context["ringkasan_sesi"], context["pola_pribadi"]
    kind = topic(question)
    if kind == "alarm":
        text = answer_alarm(summary)
    elif kind == "kapan":
        text = answer_when(summary)
    elif kind == "saran":
        text = answer_advice(summary, context["aturan_istirahat"], headline)
    else:
        text = answer_summary(summary)
    return f"{text}\n\n{DISCLAIMER}"


PROVIDERS = ("Offline template", "Gemini", "Ollama (local)")
SYSTEM_PROMPT = (
    "You are the assistant for ShiftGuard, a shift-worker drowsiness monitor. Answer in simple English, "
    "at most 5 sentences. Use ONLY the numbers, times, and values written in the session data JSON. "
    "Do not invent, estimate, or compute new numbers. If the requested data is not in the JSON, "
    "say that the data was not recorded. Do not give medical diagnoses. You cannot control the alarm, "
    "buzzer, relay, or any device. Close with a reminder that ShiftGuard is a helper tool, not a replacement for rest."
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


class LLMError(RuntimeError):
    pass


def user_prompt(question, context):
    return f"Session data (JSON):\n{json.dumps(context, ensure_ascii=False)}\n\nQuestion: {question}"


def post_json(url, body, headers, timeout, opener):
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", **headers})
    try:
        with opener(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise LLMError(f"HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise LLMError(f"could not connect ({getattr(error, 'reason', error)})") from error
    except ValueError as error:
        raise LLMError("the reply is not JSON") from error


def ask_gemini(question, context, key, model, timeout=20, opener=urllib.request.urlopen):
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt(question, context)}]}],
        "generationConfig": {"temperature": 0.2},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    data = post_json(url, body, {"x-goog-api-key": key}, timeout, opener)
    try:
        return "".join(part.get("text", "") for part in data["candidates"][0]["content"]["parts"]).strip()
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError("the Gemini reply is empty or blocked") from error


def ask_ollama(question, context, host, model, timeout=60, opener=urllib.request.urlopen):
    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.2},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(question, context)}],
    }
    data = post_json(f"{host.rstrip('/')}/api/chat", body, {}, timeout, opener)
    try:
        return data["message"]["content"].strip()
    except (KeyError, TypeError) as error:
        raise LLMError("the Ollama reply is empty") from error


def numbers(text):
    return [float(match.replace(",", ".")) for match in NUMBER.findall(text)]


def unsupported_numbers(answer, context, question=""):
    allowed = numbers(json.dumps(context, ensure_ascii=False)) + numbers(question)
    return [
        value for value in numbers(answer)
        if not any(abs(value - known) < 0.051 or (value.is_integer() and abs(value - known) <= 0.5) for known in allowed)
    ]


def answer(question, context, provider, settings_cfg, env=None, ask=None):
    env = os.environ if env is None else env
    offline = template_answer(question, context)
    if provider == PROVIDERS[0]:
        return offline, "Offline template"
    try:
        if provider == PROVIDERS[1]:
            key = env.get("GEMINI_API_KEY", "").strip()
            if not key:
                raise LLMError("GEMINI_API_KEY is not set in the .env file")
            model = env.get("GEMINI_MODEL") or settings_cfg["gemini_model"]
            text = (ask or ask_gemini)(question, context, key, model, settings_cfg["timeout_s"])
            source = f"Gemini ({model})"
        else:
            model = env.get("OLLAMA_MODEL") or settings_cfg["ollama_model"]
            host = env.get("OLLAMA_HOST") or settings_cfg["ollama_host"]
            text = (ask or ask_ollama)(question, context, host, model, settings_cfg["timeout_s"])
            source = f"Ollama ({model})"
    except LLMError as error:
        return offline, f"Offline template, because {provider} failed: {error}"
    if not text:
        return offline, f"Offline template, because {provider} gave no answer"
    extra = unsupported_numbers(text, context, question)
    if extra:
        listed = ", ".join(f"{value:g}" for value in extra[:5])
        return offline, f"Offline template, because the {provider} answer contained numbers that are not in the data ({listed})"
    return text, source
