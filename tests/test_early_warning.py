import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import early_warning as ew


def session(minutes, episode_minutes=(), sid="S1"):
    n = minutes * 20
    ts = pd.Timestamp("2026-12-01 22:00") + pd.to_timedelta(np.arange(n) * 3, unit="s")
    status = np.zeros(n, dtype=int)
    for m in episode_minutes:
        status[m * 20: m * 20 + 2] = 2
    return pd.DataFrame({"timestamp": ts, "session_id": sid, "status": status,
                         "perclos": np.linspace(0, 0.5, n), "blink_count": 1, "temp": 25.0, "ldr": 2500.0})


class TestEarlyWarning(unittest.TestCase):
    def test_label_marks_episode_within_horizon(self):
        ds = ew.build_dataset(session(30, episode_minutes=[20]))
        by_min = ds.set_index("menit_sesi")["label"]
        for m in range(16, 21):
            self.assertEqual(by_min[float(m)], 1)
        self.assertEqual(by_min[15.0], 0)
        self.assertEqual(by_min[21.0], 0)

    def test_needs_lookback_and_future(self):
        ds = ew.build_dataset(session(30))
        self.assertEqual(ds["menit_sesi"].min(), 10.0)
        self.assertEqual(ds["menit_sesi"].max(), 25.0)

    def test_features_do_not_see_future(self):
        a = session(30)
        b = a.copy()
        b.loc[b.index >= 20 * 20, "perclos"] = 1.0
        fa = ew.build_dataset(a).set_index("menit_sesi")
        fb = ew.build_dataset(b).set_index("menit_sesi")
        for m in range(10, 21):
            for f in ("perclos_rata_5", "perclos_rata_10", "perclos_kemiringan_10"):
                self.assertAlmostEqual(fa.loc[float(m), f], fb.loc[float(m), f])

    def test_simulation_is_marked(self):
        sim = ew.simulate(n_people=1, n_days=1)
        self.assertTrue((sim["sumber"] == "SIMULATION").all())


if __name__ == "__main__":
    unittest.main()
