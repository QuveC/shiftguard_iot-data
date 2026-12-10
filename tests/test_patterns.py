import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import patterns as pt


def session(start, minutes, episodes_at_min=(), lelah_from_min=None, sid="S1", temp=25.0, ldr=2500.0):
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
        df = session("2026-12-01 22:00", 10, episodes_at_min=[1, 5])
        data = pt.prepare(df)
        self.assertEqual(int(data["awal_episode"].sum()), 2)

    def test_rate_and_exposure(self):
        df = session("2026-12-01 22:00", 60, episodes_at_min=range(0, 60, 10))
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
        df = session("2026-12-01 22:00", 20)
        r = pt.group_rates(pt.prepare(df), "jam")[0]
        self.assertFalse(r["data_cukup"])
        self.assertEqual(r["catatan"], "data belum cukup")

    def test_lelah_percentage(self):
        df = session("2026-12-01 22:00", 40, lelah_from_min=30)
        r = pt.group_rates(pt.prepare(df), "jam")[0]
        self.assertAlmostEqual(r["persen_waktu_lelah"], 25.0)

    def test_session_duration_bins(self):
        df = session("2026-12-01 22:00", 90)
        rows = {r["kelompok"]: r for r in pt.group_rates(pt.prepare(df), "lama_sesi")}
        self.assertAlmostEqual(rows["0-30 menit"]["menit_pemakaian"], 30.0)
        self.assertAlmostEqual(rows["30-60 menit"]["menit_pemakaian"], 30.0)
        self.assertAlmostEqual(rows["60-120 menit"]["menit_pemakaian"], 30.0)

    def test_summary_only_for_clear_difference(self):
        quiet = session("2026-12-01 20:00", 120, sid="S1")
        busy = session("2026-12-02 02:00", 120, episodes_at_min=range(0, 120, 2), sid="S2")
        result = pt.analyze(pd.concat([quiet, busy], ignore_index=True))
        jam = [s for s in result["ringkasan"] if "kelompok jam" in s]
        self.assertEqual(len(jam), 2)
        self.assertTrue(any("02-04" in s and "lebih tinggi" in s for s in jam))

    def test_no_summary_when_overlapping(self):
        a = session("2026-12-01 20:00", 60, episodes_at_min=[10, 40], sid="S1")
        b = session("2026-12-02 02:00", 60, episodes_at_min=[5, 30, 50], sid="S2")
        result = pt.analyze(pd.concat([a, b], ignore_index=True))
        self.assertFalse([s for s in result["ringkasan"] if "kelompok jam" in s])

    def test_invalid_status_rejected(self):
        df = session("2026-12-01 22:00", 5)
        df.loc[0, "status"] = 5
        with self.assertRaises(ValueError):
            pt.prepare(df)


if __name__ == "__main__":
    unittest.main()
