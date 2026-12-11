import pytest

from calibration import CalibrationRun, Quality, placed
from common import WINDOW_S
from features import CALIB_WINDOWS

EAR, PITCH = 0.30, 0.40
GOOD_BOX = (0.35, 0.25, 0.65, 0.75)
RULES = {"countdown_s": 3, "max_attempts": 2}


def feed(run, seconds, start=0.0, fps=10, ear=EAR, pitch=PITCH, face=True, box=GOOD_BOX, brightness=120.0, ldr=2400):
    t = start
    for _ in range(int(seconds * fps)):
        run.add(t, (ear, 0.1, pitch) if face else None, box if face else None, brightness, ldr)
        t += 1.0 / fps
    return t


def test_good_calibration_finishes_with_baseline():
    run = CalibrationRun(RULES)
    feed(run, 7)
    assert run.done and run.result["ear"] == pytest.approx(EAR) and run.result["pitch"] == pytest.approx(PITCH)
    assert run.result["dkal"] is None
    assert all(item["status"] == "ok" for item in run.status()["checks"])
    assert run.status()["progress"] == 1.0


def test_calibrated_model_also_measures_30_second_pattern():
    run = CalibrationRun(RULES, needs_dkal=True, step_s=1.0)
    t = feed(run, 7)
    assert run.phase == "patokan"
    feed(run, CALIB_WINDOWS * WINDOW_S + 4, start=t)
    assert run.done and set(run.result["dkal"]) >= {"ear_mean", "perclos", "pitch_mean"}
    assert run.result["dkal"]["perclos"] == 0.0


def test_countdown_waits_until_face_is_centered():
    run = CalibrationRun(RULES)
    t = feed(run, 5, box=(0.0, 0.3, 0.25, 0.7))
    status = run.status()
    assert run.phase == "persiapan" and "move to the center" in status["message"] and status["countdown"] is None
    feed(run, 1, start=t)
    status = run.status()
    assert run.phase == "persiapan" and status["countdown"] in (2, 3)


def test_small_face_asks_to_move_closer():
    run = CalibrationRun(RULES)
    feed(run, 2, box=(0.47, 0.45, 0.53, 0.55))
    assert "move closer to the camera" in run.status()["message"]


def test_missing_face_during_measurement_restarts_with_reason():
    run = CalibrationRun(RULES)
    t = feed(run, 3.2)
    t = feed(run, 1, start=t)
    feed(run, 4, start=t, face=False)
    assert run.attempt == 2 and "Face" in run.reason and run.phase == "persiapan"


def test_head_not_upright_fails_after_max_attempts():
    run = CalibrationRun(RULES)
    feed(run, 20, pitch=0.8)
    assert run.failed and run.reason.startswith("Head not upright")
    assert "Calibration failed" in run.status()["message"]


def test_moving_head_is_rejected():
    quality = Quality({**CalibrationRun(RULES).rules})
    for i in range(30):
        quality.add(i * 0.1, (EAR, 0.1, 0.3 if i % 2 else 0.45), GOOD_BOX, 120.0, 2400)
    assert quality.failure(EAR) == "Head moving too much, hold an upright position"


def test_dark_image_fails_but_dark_room_only_warns():
    dark = CalibrationRun(RULES, dark_ldr=2900)
    feed(dark, 20, brightness=20.0)
    assert dark.failed and "too dark" in dark.reason
    room = CalibrationRun(RULES, dark_ldr=2900)
    feed(room, 7, ldr=3100)
    checks = {item["kunci"]: item for item in room.status()["checks"]}
    assert room.done and checks["cahaya"]["status"] == "warn" and "dark" in checks["cahaya"]["teks"]


def test_long_blink_restarts_calibration():
    run = CalibrationRun(RULES)
    t = feed(run, 3.5)
    t = feed(run, 1.3, start=t)
    t = feed(run, 1.5, start=t, ear=EAR * 0.4)
    feed(run, 1, start=t)
    assert run.attempt == 2 and "Eyes closed" in run.reason


def test_long_blink_in_pattern_phase_restarts():
    run = CalibrationRun(RULES, needs_dkal=True)
    t = feed(run, 7)
    t = feed(run, 4, start=t)
    feed(run, 2.5, start=t, ear=EAR * 0.4)
    assert run.attempt == 2 and "Eyes closed" in run.reason


def test_status_reports_progress_and_all_checks():
    run = CalibrationRun(RULES, needs_dkal=True)
    feed(run, 1.5)
    status = run.status()
    assert status["phase"] == "persiapan" and status["countdown"] == 2
    assert 0 < status["progress"] < 0.1 and status["remaining_s"] > 30
    assert [item["kunci"] for item in status["checks"]] == ["wajah", "posisi", "kepala", "cahaya", "kedip"]


def test_box_placement_rules():
    rules = CalibrationRun(RULES).rules
    assert placed(GOOD_BOX, rules) and placed(None, rules) is None
    assert not placed((0.7, 0.3, 0.95, 0.7), rules) and not placed((0.48, 0.48, 0.52, 0.52), rules)
