import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import evaluation as ev
from features import (CALIB_BASE, CALIB_SUFFIX, CALIB_WINDOWS, ENV_FEATURES, FACE_FEATURES, FORBIDDEN, add_session_calibration,
                      apply_calibration, calibration_baseline, check_bundle_features, check_columns)

DATA = ROOT / "data" / "dataset_v2.csv"


@unittest.skipUnless(DATA.exists(), "data/dataset_v2.csv belum ada")
class TestDatasetConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(DATA)

    def test_perclos_zero_means_no_closure(self):
        bad = self.df[(self.df.perclos == 0) & (self.df.longest_closure_s > 0)]
        self.assertEqual(len(bad), 0)

    def test_longest_closure_inside_window(self):
        self.assertLessEqual(self.df.longest_closure_s.max(), 3.0)

    def test_carry_capped(self):
        self.assertLessEqual(self.df.closure_carry_s.max(), 10.0)

    def test_has_session_and_three_classes_per_session(self):
        self.assertIn("session_id", self.df)
        per = self.df.groupby("session_id")["label"].nunique()
        self.assertTrue((per == 3).all())


class TestFeatureList(unittest.TestCase):
    def test_no_forbidden_columns(self):
        self.assertFalse(set(FACE_FEATURES + ENV_FEATURES) & set(FORBIDDEN))

    def test_forbidden_rejected(self):
        with self.assertRaises(ValueError):
            check_columns(["session_s", "perclos"], ["perclos", "session_s"])

    def test_engine_order_must_match(self):
        bundle = {"features": ["perclos", "ear_mean"]}
        self.assertEqual(check_bundle_features(bundle, ["perclos", "ear_mean"]), ["perclos", "ear_mean"])
        with self.assertRaises(ValueError):
            check_bundle_features(bundle, ["ear_mean", "perclos"])


class TestSessionCalibration(unittest.TestCase):
    def frame(self, sid, labels, ear):
        n = len(labels)
        data = {f: np.zeros(n) for f in CALIB_BASE}
        data["ear_mean"] = np.asarray(ear, dtype=float)
        return pd.DataFrame({"session_id": sid, "label": labels, **data})

    def test_delta_against_first_windows(self):
        ear = [0.30] * CALIB_WINDOWS + [0.30, 0.15]
        df = self.frame("A_S1", [0] * CALIB_WINDOWS + [0, 2], ear)
        out, base = add_session_calibration(df)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(base["A_S1"]["ear_mean"], 0.30)
        self.assertEqual(out["ear_mean" + CALIB_SUFFIX].round(6).tolist(), [0.0, -0.15])

    def test_each_session_uses_own_baseline(self):
        a = self.frame("A_S1", [0] * CALIB_WINDOWS + [1], [0.30] * CALIB_WINDOWS + [0.20])
        b = self.frame("B_S1", [0] * CALIB_WINDOWS + [1], [0.20] * CALIB_WINDOWS + [0.10])
        out, _ = add_session_calibration(pd.concat([a, b], ignore_index=True))
        self.assertEqual(out["ear_mean" + CALIB_SUFFIX].round(6).tolist(), [-0.10, -0.10])

    def test_calibration_must_be_safe(self):
        df = self.frame("A_S1", [0] * (CALIB_WINDOWS - 1) + [2, 0], [0.3] * (CALIB_WINDOWS + 1))
        with self.assertRaises(ValueError):
            add_session_calibration(df)

    def test_live_path_matches_training_path(self):
        df = self.frame("A_S1", [0] * CALIB_WINDOWS + [0, 1, 2], [0.31, 0.29] * 5 + [0.3, 0.2, 0.1])
        out, _ = add_session_calibration(df)
        live = apply_calibration(df.iloc[CALIB_WINDOWS:].reset_index(drop=True), calibration_baseline(df.iloc[:CALIB_WINDOWS]))
        cols = [f + CALIB_SUFFIX for f in CALIB_BASE]
        np.testing.assert_allclose(out[cols].to_numpy(), live[cols].to_numpy())

    def test_too_few_windows_rejected(self):
        with self.assertRaises(ValueError):
            calibration_baseline(self.frame("A_S1", [0] * 3, [0.3] * 3))


def toy(labels_by_session):
    rows = []
    t = pd.Timestamp("2026-12-01 20:00")
    for sid, labels in labels_by_session.items():
        for lab in labels:
            rows.append({"timestamp": t.isoformat(), "subject": sid[0], "session_id": sid, "label": lab})
            t += pd.Timedelta(seconds=3)
    return pd.DataFrame(rows)


class TestEvaluation(unittest.TestCase):
    def test_majority_smooth(self):
        p = np.array([0, 0, 2, 0, 0, 1, 1, 1])
        self.assertEqual(ev.majority_smooth(p).tolist(), [0, 0, 0, 0, 0, 0, 1, 1])

    def test_smooth_tie_keeps_latest(self):
        self.assertEqual(ev.majority_smooth(np.array([0, 1, 2])).tolist(), [0, 1, 2])

    def test_switches_per_minute(self):
        seq = np.array([0] * 10 + [1] * 10)
        self.assertAlmostEqual(ev.switches_per_minute(seq), 1.0)

    def test_groups_by_session_when_two_subjects(self):
        df = toy({"A_S1": [0] * 5 + [1] * 5, "B_S1": [0] * 5 + [2] * 5})
        groups, scheme = ev.primary_groups(df)
        self.assertEqual(set(groups), {"A_S1", "B_S1"})
        self.assertIn("session_id", scheme)

    def test_v1_blocks_without_session_id(self):
        df = toy({"A_S1": [0] * 3 + [1] * 3 + [2] * 3 + [0] * 3 + [1] * 3 + [2] * 3}).drop(columns="session_id")
        groups, scheme = ev.primary_groups(df)
        self.assertEqual(groups.tolist(), ["A_blok1"] * 9 + ["A_blok2"] * 9)

    def test_time_chunks_keep_all_classes_per_fold(self):
        df = toy({"A_S1": [0] * 20 + [1] * 20 + [2] * 20})
        chunks = ev.time_chunks(df, k=5)
        for c in range(5):
            self.assertEqual(set(df.label[chunks == c]), {0, 1, 2})
            for lab in (0, 1, 2):
                idx = np.flatnonzero((chunks == c) & (df.label.to_numpy() == lab))
                self.assertTrue(np.all(np.diff(idx) == 1))

    def test_select_model_prefers_recall_within_tolerance(self):
        res = {
            "Dummy (kelas terbanyak)": {"f1_macro": 0.9, "recall_bahaya": 1.0},
            "A": {"f1_macro": 0.50, "recall_bahaya": 0.70},
            "B": {"f1_macro": 0.48, "recall_bahaya": 0.90},
            "C": {"f1_macro": 0.40, "recall_bahaya": 0.99},
        }
        self.assertEqual(ev.select_model(res), "B")


if __name__ == "__main__":
    unittest.main()
