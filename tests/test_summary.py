import pandas as pd

from summary import episode_count, event_text, rest_needed, session_summary

START = "2026-12-10T20:00:00"
SESSION = {"id": 1, "user": "A", "mode": "live", "started_at": START, "ended_at": "2026-12-10T20:10:00"}


def frame(states, yawns=None, minutes_apart=1):
    ts = [(pd.Timestamp(START) + pd.Timedelta(minutes=i * minutes_apart)).isoformat() for i in range(len(states))]
    return pd.DataFrame({
        "ts": ts,
        "state": states,
        "yawn": yawns or [0] * len(states),
        "perclos": [0.1 * s for s in states],
        "longest_closure_s": [0.5 * s for s in states],
        "temp": [26.0] * len(states),
        "hum": [60.0] * len(states),
        "ldr": [3000] * len(states),
        "reason": [("Mata tertutup lama" if s == 2 else None) for s in states],
    })


def events(*responses):
    return pd.DataFrame({
        "ts": [START] * len(responses),
        "type": ["uji_lulus"] * len(responses),
        "detail": [str(r) for r in responses],
    })


def test_episode_count_counts_rising_edges():
    assert episode_count([0, 1, 1, 0, 1, 0, 0, 1]) == 3


def test_rest_needed_within_window():
    times = ["2026-12-10T20:04:00", "2026-12-10T20:08:00"]
    assert rest_needed(times, 2, 30) == (True, pd.Timestamp("2026-12-10T20:08:00"))
    assert rest_needed(["2026-12-10T20:00:00", "2026-12-10T20:45:00"], 2, 30) == (False, None)


def test_session_summary_numbers(cfg):
    windows = frame([0, 0, 1, 1, 2, 2, 1, 0, 2, 0], yawns=[0, 1, 1, 0, 0, 0, 1, 0, 0, 0])
    entries = pd.DataFrame({
        "ts": ["2026-12-10T20:04:00", "2026-12-10T20:08:00"],
        "type": ["masuk_bahaya"] * 2,
        "detail": ["probabilitas BAHAYA 70% · Mata tertutup 1.0 detik", "probabilitas BAHAYA 90% · Kepala menunduk"],
    })
    s = session_summary(SESSION, windows, pd.concat([events(4.0, 6.0), entries], ignore_index=True), cfg)
    assert s["durasi_menit"] == 10.0
    assert s["persen_waktu"] == {"SAFE": 40.0, "DROWSY": 30.0, "DANGER": 30.0}
    assert s["episode_bahaya"] == 2
    assert s["episode_menguap"] == 2
    assert s["lelah_pertama_menit"] == 2.0
    assert s["bahaya_pertama_menit"] == 4.0
    assert s["mata_tertutup_terlama_detik"] == 1.0
    assert s["waktu_respons_detik"] == {"rata_rata": 5.0, "terlama": 6.0}
    assert s["istirahat_disarankan"] is True
    assert s["lingkungan"]["cahaya"] == "gelap"
    assert s["alasan_bahaya"] == [
        {"waktu": "20:04:00", "alasan": "probabilitas BAHAYA 70% · Mata tertutup 1.0 detik"},
        {"waktu": "20:08:00", "alasan": "probabilitas BAHAYA 90% · Kepala menunduk"},
    ]
    assert s["tanda_saat_bahaya"] == {"long eye closure": 3}


def test_no_rest_when_episodes_far_apart(cfg):
    windows = frame([2, 0, 0, 2], minutes_apart=20)
    assert session_summary({**SESSION, "ended_at": None}, windows, events(), cfg)["istirahat_disarankan"] is False


def test_empty_session_summary(cfg):
    s = session_summary(SESSION, pd.DataFrame(), pd.DataFrame(), cfg)
    assert s["episode_bahaya"] == 0 and s["durasi_menit"] == 0.0


def test_event_text():
    assert event_text("uji_lulus", "4.25") == "Passed the awareness test (response time 4.2 seconds)"
    assert event_text("kamera_putus", "") == "Camera disconnected"
