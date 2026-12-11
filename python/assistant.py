import json
import os
import re
import urllib.error
import urllib.request

DISCLAIMER = "ShiftGuard adalah alat bantu, bukan pengganti tidur dan istirahat yang cukup."

TOPICS = (
    ("alarm", re.compile(r"kenapa|mengapa|alarm|bunyi|buzzer|bahaya", re.I)),
    ("kapan", re.compile(r"kapan|mulai lelah|jam berapa|menit ke", re.I)),
    ("saran", re.compile(r"apa yang|sebaiknya|saran|harus|lakukan|istirahat", re.I)),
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
        return "tidak tercatat"
    text = f"{value:g}" if isinstance(value, (int, float)) else str(value)
    return f"{text}{unit}"


def answer_alarm(s):
    if not s["episode_bahaya"]:
        return "Di sesi ini model tidak pernah memutuskan BAHAYA, jadi buzzer tidak berbunyi."
    lines = [f"Buzzer berbunyi karena model memutuskan status BAHAYA sebanyak {s['episode_bahaya']} episode."]
    if s["alasan_bahaya"]:
        last = s["alasan_bahaya"][-1]
        lines.append(f"Yang terakhir pukul {last['waktu']}: {last['alasan']}.")
    if s["tanda_saat_bahaya"]:
        signs = ", ".join(f"{name} ({count} jendela)" for name, count in s["tanda_saat_bahaya"].items())
        lines.append(f"Tanda yang paling sering terlihat saat BAHAYA: {signs}.")
    lines.append(
        f"Mata tertutup terlama dalam satu jendela {fmt(s['mata_tertutup_terlama_detik'], ' detik')}, "
        f"PERCLOS rata-rata sesi {fmt(s['perclos_rata_persen'], '%')}."
    )
    if s["waktu_respons_detik"]:
        lines.append(f"Waktu respons rata-rata sampai lulus uji kesadaran {fmt(s['waktu_respons_detik']['rata_rata'], ' detik')}.")
    return " ".join(lines)


def answer_when(s):
    lines = []
    if s["lelah_pertama_menit"] is None:
        lines.append("Status LELAH tidak muncul di sesi ini.")
    else:
        lines.append(f"Status LELAH pertama kali muncul pada menit ke-{fmt(s['lelah_pertama_menit'])} sejak sesi dimulai.")
    if s["bahaya_pertama_menit"] is not None:
        lines.append(f"Status BAHAYA pertama kali muncul pada menit ke-{fmt(s['bahaya_pertama_menit'])}.")
    return " ".join(lines)


def answer_advice(s, rule, headline):
    p = s["persen_waktu"]
    lines = []
    if s["istirahat_disarankan"]:
        lines.append(
            f"Berhenti dan istirahat dulu. Ada {rule['episode_bahaya']} episode BAHAYA atau lebih "
            f"dalam {rule['dalam_menit']} menit di sesi ini."
        )
    elif p["LELAH"] or p["BAHAYA"]:
        lines.append(
            f"Anda berada di status LELAH {fmt(p['LELAH'], '%')} dan BAHAYA {fmt(p['BAHAYA'], '%')} dari waktu sesi. "
            "Rencanakan istirahat sebelum lanjut."
        )
    else:
        lines.append(f"Sesi ini aman (SAFE {fmt(p['SAFE'], '%')}). Tetap istirahat sesuai jadwal.")
    if s["lingkungan"]["cahaya"] == "gelap":
        lines.append("Ruangan tercatat gelap, dan kondisi gelap meningkatkan risiko kantuk.")
    if headline:
        lines.append(f"Dari riwayat Anda: {headline}")
    return " ".join(lines)


def answer_summary(s):
    p = s["persen_waktu"]
    env = s["lingkungan"]
    return (
        f"Sesi {s['sesi']} milik {s['pengguna']} berlangsung {fmt(s['durasi_menit'], ' menit')}. "
        f"Waktu di tiap status: SAFE {fmt(p['SAFE'], '%')}, LELAH {fmt(p['LELAH'], '%')}, BAHAYA {fmt(p['BAHAYA'], '%')}. "
        f"Episode BAHAYA {s['episode_bahaya']}, episode menguap {s['episode_menguap']}. "
        f"Suhu rata-rata {fmt(env['suhu_c'], ' °C')}, kelembapan {fmt(env['kelembapan_persen'], '%')}, cahaya {fmt(env['cahaya'])}."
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


PROVIDERS = ("Template offline", "Gemini", "Ollama (lokal)")
SYSTEM_PROMPT = (
    "Anda asisten aplikasi ShiftGuard, pemantau kantuk pekerja shift. Jawab dalam bahasa Indonesia yang sederhana, "
    "paling banyak 5 kalimat. Gunakan HANYA angka, jam, dan nilai yang tertulis di JSON data sesi. "
    "Jangan mengarang, memperkirakan, atau menghitung angka baru. Kalau data yang ditanyakan tidak ada di JSON, "
    "katakan bahwa data itu tidak tercatat. Jangan memberi diagnosis medis. Anda tidak bisa mengendalikan alarm, "
    "buzzer, relay, atau perangkat apa pun. Tutup dengan pengingat bahwa ShiftGuard adalah alat bantu, bukan pengganti istirahat."
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


class LLMError(RuntimeError):
    pass


def user_prompt(question, context):
    return f"Data sesi (JSON):\n{json.dumps(context, ensure_ascii=False)}\n\nPertanyaan: {question}"


def post_json(url, body, headers, timeout, opener):
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", **headers})
    try:
        with opener(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise LLMError(f"HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise LLMError(f"tidak bisa tersambung ({getattr(error, 'reason', error)})") from error
    except ValueError as error:
        raise LLMError("balasan bukan JSON") from error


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
        raise LLMError("balasan Gemini kosong atau diblokir") from error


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
        raise LLMError("balasan Ollama kosong") from error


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
        return offline, "Template offline"
    try:
        if provider == PROVIDERS[1]:
            key = env.get("GEMINI_API_KEY", "").strip()
            if not key:
                raise LLMError("GEMINI_API_KEY belum diisi di file .env")
            model = env.get("GEMINI_MODEL") or settings_cfg["gemini_model"]
            text = (ask or ask_gemini)(question, context, key, model, settings_cfg["timeout_s"])
            source = f"Gemini ({model})"
        else:
            model = env.get("OLLAMA_MODEL") or settings_cfg["ollama_model"]
            host = env.get("OLLAMA_HOST") or settings_cfg["ollama_host"]
            text = (ask or ask_ollama)(question, context, host, model, settings_cfg["timeout_s"])
            source = f"Ollama ({model})"
    except LLMError as error:
        return offline, f"Template offline, karena {provider} gagal: {error}"
    if not text:
        return offline, f"Template offline, karena {provider} tidak memberi jawaban"
    extra = unsupported_numbers(text, context, question)
    if extra:
        listed = ", ".join(f"{value:g}" for value in extra[:5])
        return offline, f"Template offline, karena jawaban {provider} memuat angka yang tidak ada di data ({listed})"
    return text, source
