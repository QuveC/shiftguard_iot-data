import pandas as pd

from explain import sign_counts
from settings import SIMULATED_MODES, STATES

EVENTS = {
    "mulai_sesi": "Session started",
    "selesai_sesi": "Session ended",
    "masuk_bahaya": f"Entered {STATES[2]}",
    "uji_lulus": "Passed the awareness test",
    "alarm_darurat": "Alarm turned off with the emergency button",
    "wajah_hilang": "Face not visible for more than 5 seconds",
    "kamera_putus": "Camera disconnected",
    "kamera_tersambung": "Camera reconnected",
    "serial_putus": "ESP32 Serial disconnected",
    "cek_kesiapan": "Readiness check",
    "kalibrasi_sesi": "Session start calibration done",
    "galat": "Engine error, monitoring continued",
}


def event_text(kind, detail):
    label = EVENTS.get(kind, kind)
    if kind == "uji_lulus" and detail:
        return f"{label} (response time {float(detail):.1f} seconds)"
    return f"{label}: {detail}" if detail else label


def light_level(ldr, bins):
    if ldr is None or pd.isna(ldr):
        return None
    if ldr < bins[0]:
        return "terang"
    return "sedang" if ldr < bins[1] else "gelap"


def episode_starts(states):
    states = pd.Series(states).reset_index(drop=True)
    return (states == 2) & (states.shift(fill_value=-1) != 2)


def episode_count(flags):
    flags = pd.Series(flags).fillna(0).astype(bool).reset_index(drop=True)
    return int((flags & ~flags.shift(fill_value=False)).sum())


def rest_needed(times, episodes, window_min):
    times = sorted(pd.to_datetime(pd.Series(times), format="ISO8601"))
    span = pd.Timedelta(minutes=window_min)
    for i in range(len(times) - episodes + 1):
        if times[i + episodes - 1] - times[i] <= span:
            return True, times[i + episodes - 1]
    return False, None


def response_times(events):
    if events.empty:
        return []
    detail = events.loc[events["type"] == "uji_lulus", "detail"]
    return pd.to_numeric(detail, errors="coerce").dropna().tolist()


def minutes_between(start, end):
    return round((pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 60, 1)


def first_minute(windows, start, state):
    hit = windows.loc[windows["state"] == state, "ts"]
    return None if hit.empty else minutes_between(start, hit.iloc[0])


def mean_or_none(series, digits=1):
    value = pd.to_numeric(series, errors="coerce").mean()
    return None if pd.isna(value) else round(float(value), digits)


def max_or_none(series, digits=1):
    value = pd.to_numeric(series, errors="coerce").max()
    return None if pd.isna(value) else round(float(value), digits)


def session_summary(session, windows, events, cfg):
    start = session["started_at"]
    summary = {
        "pengguna": session["user"],
        "sesi": int(session["id"]),
        "data_simulasi": session["mode"] in SIMULATED_MODES,
        "mulai": start,
        "selesai": session["ended_at"],
        "durasi_menit": 0.0,
        "persen_waktu": {name: 0.0 for name in STATES.values()},
        "episode_bahaya": 0,
        "episode_menguap": 0,
        "lelah_pertama_menit": None,
        "bahaya_pertama_menit": None,
        "perclos_rata_persen": None,
        "mata_tertutup_terlama_detik": None,
        "lingkungan": {"suhu_c": None, "kelembapan_persen": None, "ldr": None, "cahaya": None},
        "waktu_respons_detik": None,
        "istirahat_disarankan": False,
        "istirahat_sejak": None,
        "alasan_bahaya": [],
        "tanda_saat_bahaya": {},
        "kejadian": [],
    }
    if windows.empty:
        return summary
    end = session["ended_at"] or windows["ts"].iloc[-1]
    shares = windows["state"].value_counts(normalize=True)
    starts = windows.loc[episode_starts(windows["state"]).values, "ts"]
    rest, rest_at = rest_needed(starts, cfg["rest"]["bahaya_episodes"], cfg["rest"]["window_min"])
    responses = response_times(events)
    ldr = mean_or_none(windows["ldr"], 0)
    summary.update(
        durasi_menit=minutes_between(start, end),
        persen_waktu={name: round(100 * float(shares.get(code, 0.0)), 1) for code, name in STATES.items()},
        episode_bahaya=len(starts),
        episode_menguap=episode_count(windows["yawn"]),
        lelah_pertama_menit=first_minute(windows, start, 1),
        bahaya_pertama_menit=first_minute(windows, start, 2),
        perclos_rata_persen=mean_or_none(windows["perclos"] * 100),
        mata_tertutup_terlama_detik=max_or_none(windows["longest_closure_s"]),
        lingkungan={
            "suhu_c": mean_or_none(windows["temp"]),
            "kelembapan_persen": mean_or_none(windows["hum"]),
            "ldr": ldr,
            "cahaya": light_level(ldr, cfg["environment"]["ldr_bins"]),
        },
        waktu_respons_detik=(
            {"rata_rata": round(sum(responses) / len(responses), 1), "terlama": round(max(responses), 1)} if responses else None
        ),
        istirahat_disarankan=rest,
        istirahat_sejak=None if rest_at is None else rest_at.isoformat(timespec="seconds"),
        alasan_bahaya=[
            {"waktu": row.ts[11:19], "alasan": row.detail}
            for row in events[events["type"] == "masuk_bahaya"].itertuples()
            if row.detail
        ][-5:],
        tanda_saat_bahaya=sign_counts(windows.loc[windows["state"] == 2, "reason"].dropna()),
        kejadian=[
            {"waktu": row.ts[11:19], "kejadian": event_text(row.type, row.detail)}
            for row in events.itertuples()
            if row.type not in ("mulai_sesi", "selesai_sesi")
        ][:30],
    )
    return summary
