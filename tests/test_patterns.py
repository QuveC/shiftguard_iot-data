from datetime import datetime

import pandas as pd
import pytest

import patterns

MONDAY = pd.Timestamp("2026-12-07")


def session(session_id, start_hour, states, temp=25.0, ldr=3000):
    start = MONDAY + pd.Timedelta(hours=start_hour)
    return pd.DataFrame({
        "session_id": session_id,
        "ts": [(start + pd.Timedelta(minutes=i)).isoformat() for i in range(len(states))],
        "state": states,
        "temp": temp,
        "ldr": ldr,
        "started_at": start.isoformat(),
        "step_s": 60.0,
        "mode": "riwayat",
    })


def night_states():
    states = [0] * 60
    for minute in (40, 45, 50):
        states[minute] = 2
    states[10:16] = [1] * 6
    return states


@pytest.fixture
def prepared(cfg):
    frame = pd.concat([session(1, 2, night_states()), session(2, 14, [0] * 60, temp=31.0, ldr=2300)], ignore_index=True)
    return patterns.prepare(frame, cfg)


def test_rates_are_divided_by_time(prepared, cfg):
    table = patterns.risk(prepared, "blok", cfg["patterns"]["min_minutes"]).set_index("blok")
    assert table.loc["02.00–04.00", "menit"] == 60
    assert table.loc["02.00–04.00", "bahaya_per_jam"] == 3.0
    assert table.loc["14.00–16.00", "bahaya_per_jam"] == 0.0
    assert table.loc["02.00–04.00", "persen_lelah"] == 10.0


def test_small_groups_are_flagged(prepared, cfg):
    table = patterns.risk(prepared, "cahaya", cfg["patterns"]["min_minutes"]).set_index("cahaya")
    assert table.loc["Gelap", "cukup"] and table.loc["Terang", "cukup"]
    assert not table.loc["Sedang", "cukup"]


def test_heatmap_hides_cells_without_enough_data(prepared, cfg):
    rate, minutes = patterns.heatmap(prepared, cfg["patterns"]["min_minutes"])
    assert rate.loc[0, 2] == 3.0
    assert minutes.loc[0, 14] == 60
    assert pd.isna(rate.loc[3, 2])


def test_headline_names_risky_hours_and_duration(prepared, cfg):
    assert patterns.headline(prepared, cfg) == "Risiko Anda paling tinggi pukul 02.00–04.00 dan setelah 30 menit bekerja tanpa istirahat."


def test_headline_needs_enough_data(cfg):
    frame = session(1, 2, [0, 2, 0, 0] * 5)
    assert patterns.headline(patterns.prepare(frame, cfg), cfg) is None


def test_reminder(prepared, cfg):
    messages = patterns.reminder(prepared, cfg, datetime(2026, 12, 10, 2, 30), 45)
    assert len(messages) == 2
    assert "02.00–04.00" in messages[0] and "30 menit" in messages[1]
    assert patterns.reminder(prepared, cfg, datetime(2026, 12, 10, 10, 0), 10) == []


def test_engine_and_simulator_timestamps_can_be_mixed(cfg):
    live = session(3, 9, [0] * 5)
    live["ts"] = [ts + ".250" for ts in live["ts"]]
    prepared = patterns.prepare(pd.concat([session(1, 2, night_states()), live], ignore_index=True), cfg)
    assert len(prepared) == 65
    events = pd.DataFrame({"ts": ["2026-12-07T02:40:00", "2026-12-08T09:00:01.500"], "detail": ["4.0", "6.5"]})
    assert patterns.response_trend(events)["rata_rata"].tolist() == [4.0, 6.5]
