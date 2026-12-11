import sys
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import patterns as pt
import patterns

MONDAY = pd.Timestamp("2026-12-07")


def legacy_session(start, minutes, episodes_at_min=(), lelah_from_min=None, sid="S1", temp=25.0, ldr=2500.0):
    n = int(minutes * 20)
    ts = pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * 3, unit="s")
    status = np.zeros(n, dtype=int)
    if lelah_from_min is not None:
        status[int(lelah_from_min * 20):] = 1
    for m in episodes_at_min:
        i = int(m * 20)
        status[i:i + 2] = 2
    return pd.DataFrame({"timestamp": ts, "session_id": sid, "status": status, "temp": temp, "hum": 60.0, "ldr": ldr})


class TestPatterns(unittest.TestCase):
    def test_episode_counts_consecutive_windows_once(self):
        df = legacy_session("2026-12-01 22:00", 10, episodes_at_min=[1, 5])
        data = pt.prepare(df)
        self.assertEqual(int(data["awal_episode"].sum()), 2)

    def test_rate_and_exposure(self):
        df = legacy_session("2026-12-01 22:00", 60, episodes_at_min=range(0, 60, 10))
        rows = pt.group_rates(pt.prepare(df), "jam")
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertAlmostEqual(r["menit_pemakaian"], 60.0)
        self.assertEqual(r["episode_bahaya"], 6)
        self.assertAlmostEqual(r["episode_per_jam"], 6.0)
        self.assertLess(r["ci95_bawah"], 6.0)
        self.assertGreater(r["ci95_atas"], 6.0)
        self.assertTrue(r["data_cukup"])

    def test_poisson_ci_known_values(self):
        lo, hi = pt.poisson_ci(0, 1.0)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 3.689, places=2)
        lo, hi = pt.poisson_ci(10, 1.0)
        self.assertAlmostEqual(lo, 4.795, places=2)
        self.assertAlmostEqual(hi, 18.39, places=1)

    def test_small_group_flagged(self):
        df = legacy_session("2026-12-01 22:00", 20)
        r = pt.group_rates(pt.prepare(df), "jam")[0]
        self.assertFalse(r["data_cukup"])
        self.assertEqual(r["catatan"], "data belum cukup")

    def test_lelah_percentage(self):
        df = legacy_session("2026-12-01 22:00", 40, lelah_from_min=30)
        r = pt.group_rates(pt.prepare(df), "jam")[0]
        self.assertAlmostEqual(r["persen_waktu_lelah"], 25.0)

    def test_session_duration_bins(self):
        df = legacy_session("2026-12-01 22:00", 90)
        rows = {r["kelompok"]: r for r in pt.group_rates(pt.prepare(df), "lama_sesi")}
        self.assertAlmostEqual(rows["0-30 menit"]["menit_pemakaian"], 30.0)
        self.assertAlmostEqual(rows["30-60 menit"]["menit_pemakaian"], 30.0)
        self.assertAlmostEqual(rows["60-120 menit"]["menit_pemakaian"], 30.0)

    def test_summary_only_for_clear_difference(self):
        quiet = legacy_session("2026-12-01 20:00", 120, sid="S1")
        busy = legacy_session("2026-12-02 02:00", 120, episodes_at_min=range(0, 120, 2), sid="S2")
        result = pt.analyze(pd.concat([quiet, busy], ignore_index=True))
        jam = [s for s in result["ringkasan"] if "kelompok jam" in s]
        self.assertEqual(len(jam), 2)
        self.assertTrue(any("02-04" in s and "lebih tinggi" in s for s in jam))

    def test_no_summary_when_overlapping(self):
        a = legacy_session("2026-12-01 20:00", 60, episodes_at_min=[10, 40], sid="S1")
        b = legacy_session("2026-12-02 02:00", 60, episodes_at_min=[5, 30, 50], sid="S2")
        result = pt.analyze(pd.concat([a, b], ignore_index=True))
        self.assertFalse([s for s in result["ringkasan"] if "kelompok jam" in s])

    def test_invalid_status_rejected(self):
        df = legacy_session("2026-12-01 22:00", 5)
        df.loc[0, "status"] = 5
        with self.assertRaises(ValueError):
            pt.prepare(df)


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


if __name__ == "__main__":
    unittest.main()
