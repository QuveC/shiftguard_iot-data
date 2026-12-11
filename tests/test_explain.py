import json

import explain
from explain import Explainer

STATS = {
    "longest_closure_s": {"mean": 0.12, "std": 0.23},
    "perclos": {"mean": 0.05, "std": 0.09},
    "ear_rel_mean": {"mean": 1.25, "std": 0.25},
    "pitch_delta_max": {"mean": 0.03, "std": 0.05},
    "mar_max": {"mean": 0.12, "std": 0.14},
    "blink_count": {"mean": 0.6, "std": 0.8},
}
NORMAL = {"longest_closure_s": 0.1, "perclos": 0.05, "ear_rel_mean": 1.2, "pitch_delta_max": 0.03, "mar_max": 0.1,
          "blink_count": 1, "yawn": 0, "closure_carry_s": 0.0}


def test_safe_has_no_reason():
    assert Explainer(STATS).reason(NORMAL, 0) is None


def test_bahaya_reason_lists_top_signs_in_plain_words():
    row = {**NORMAL, "longest_closure_s": 2.3, "perclos": 0.78, "ear_rel_mean": 0.6, "pitch_delta_max": 0.2}
    reason = Explainer(STATS).reason(row, 2)
    assert reason.startswith("Mata tertutup 2.3 detik") and "PERCLOS 78% (saat segar 5%)" in reason
    assert reason.count(" · ") == 2
    assert "_" not in reason


def test_closure_continuing_from_previous_window_is_added():
    row = {**NORMAL, "longest_closure_s": 3.0, "closure_carry_s": 2.0, "perclos": 1.0}
    assert "mata tertutup 5.0 detik" in Explainer(STATS).reason(row, 2).lower()


def test_yawn_is_named():
    row = {**NORMAL, "mar_max": 0.8, "yawn": 1}
    assert Explainer(STATS).reason(row, 1) == "Menguap"


def test_no_single_sign_gives_honest_text():
    assert Explainer(STATS).reason(NORMAL, 1) == explain.MIXED
    assert Explainer({}).reason({**NORMAL, "perclos": 0.9}, 2) == explain.MIXED


def test_no_face_and_holding_reasons():
    e = Explainer(STATS)
    assert e.reason(NORMAL, 2, predicted=False) == explain.NO_FACE
    assert e.reason(NORMAL, 2, holding=True) == explain.HOLDING


def test_missing_values_are_skipped():
    row = {**NORMAL, "perclos": None, "longest_closure_s": float("nan"), "ear_rel_mean": 0.5}
    assert Explainer(STATS).reason(row, 2) == "Bukaan mata 40% dari saat segar"


def test_stats_prefer_model_card(tmp_path):
    card = tmp_path / "model_card.json"
    card.write_text(json.dumps({"version": "v9", "safe_stats": STATS}), encoding="utf-8")
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("perclos,label\n0.1,0\n0.3,0\n0.9,2\n", encoding="utf-8")
    stats, source = explain.load_stats(card, dataset)
    assert stats == STATS and "v9" in source
    stats, source = explain.load_stats(tmp_path / "tidak_ada.json", dataset)
    assert stats["perclos"]["mean"] == 0.2 and "dataset.csv" in source
    assert explain.load_stats(tmp_path / "tidak_ada.json", None)[0] == {}
