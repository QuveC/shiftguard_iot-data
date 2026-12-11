import pytest

from awareness import DEFAULTS, GazeTest, rules_from
from settings import load
from status import Alarm, StateFilter

BASE_EAR, BASE_PITCH = 0.30, 0.40
OPEN = (BASE_EAR, 0.1, BASE_PITCH)
CLOSED = (BASE_EAR * 0.5, 0.1, BASE_PITCH)
HALF = (BASE_EAR * 0.78, 0.1, BASE_PITCH)
DOWN = (BASE_EAR, 0.1, BASE_PITCH + 0.12)
SLIGHT = (BASE_EAR, 0.1, BASE_PITCH + 0.06)
SAFE, LELAH, BAHAYA = [0.9, 0.08, 0.02], [0.2, 0.7, 0.1], [0.05, 0.15, 0.8]
FPS = [5, 10, 15]


def feed(pattern, fps, test=None):
    test = test or GazeTest(BASE_EAR, BASE_PITCH)
    t, passed_at = 0.0, None
    for metrics, seconds in pattern:
        for _ in range(round(seconds * fps)):
            if test.update(t, metrics) and passed_at is None:
                passed_at = t
            t += 1 / fps
    return passed_at, test


def test_thresholds_come_from_config():
    rules = rules_from(load()["awareness"])
    assert rules == {**DEFAULTS, **rules}
    assert rules["hold_s"] == 3.0 and rules["open_ratio"] == 0.8 and rules["max_pitch_up"] == 0.08
    assert rules["blink_s"] == 0.5 and rules["face_gap_s"] == 0.5 and rules["grace_s"] == 10.0


@pytest.mark.parametrize("fps", FPS)
def test_eyes_open_three_seconds_pass(fps):
    passed_at, test = feed([(OPEN, 4.0)], fps)
    assert passed_at == pytest.approx(3.0, abs=1.01 / fps)
    assert test.passed and test.progress == 1.0 and test.resets == 0


@pytest.mark.parametrize("fps", FPS)
def test_not_yet_three_seconds_does_not_pass(fps):
    passed_at, test = feed([(OPEN, 2.8)], fps)
    assert passed_at is None and 0.8 < test.progress < 1.0


@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("blink", [0.2, 0.4])
def test_short_blink_does_not_reset_but_is_not_counted(fps, blink):
    passed_at, test = feed([(OPEN, 1.5), (CLOSED, blink), (OPEN, 3.0)], fps)
    assert passed_at is not None and test.resets == 0
    assert passed_at >= 3.0 + blink - 0.01


@pytest.mark.parametrize("fps", FPS)
def test_eyes_closed_one_second_resets(fps):
    passed_at, test = feed([(OPEN, 2.5), (CLOSED, 1.0), (OPEN, 2.5)], fps)
    assert passed_at is None and test.resets == 1 and test.reason == "Mata tertutup terlalu lama"
    passed_at, test = feed([(OPEN, 2.5), (CLOSED, 1.0), (OPEN, 3.5)], fps)
    assert passed_at == pytest.approx(2.5 + 1.0 + 3.0, abs=2.01 / fps)


@pytest.mark.parametrize("fps", FPS)
def test_half_closed_eyes_count_as_closed(fps):
    passed_at, test = feed([(HALF, 5.0)], fps)
    assert passed_at is None and test.held == 0


@pytest.mark.parametrize("fps", FPS)
def test_head_down_resets(fps):
    passed_at, test = feed([(OPEN, 2.5), (DOWN, 0.4), (OPEN, 2.5)], fps)
    assert passed_at is None and test.resets == 1 and test.reason.startswith("Kepala menunduk")


@pytest.mark.parametrize("fps", FPS)
def test_small_head_movement_within_limit_still_passes(fps):
    passed_at, _ = feed([(SLIGHT, 4.0)], fps)
    assert passed_at is not None


@pytest.mark.parametrize("fps", FPS)
def test_face_lost_briefly_does_not_reset(fps):
    passed_at, test = feed([(OPEN, 1.5), (None, 0.4), (OPEN, 2.5)], fps)
    assert passed_at is not None and test.resets == 0


@pytest.mark.parametrize("fps", FPS)
def test_face_lost_longer_resets(fps):
    passed_at, test = feed([(OPEN, 2.5), (None, 1.0), (OPEN, 2.5)], fps)
    assert passed_at is None and test.resets == 1 and test.reason == "Wajah tidak terlihat"


def test_frame_gap_from_camera_resets():
    test = GazeTest(BASE_EAR, BASE_PITCH)
    for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        test.update(t, OPEN)
    assert test.held == pytest.approx(1.0)
    test.update(2.0, OPEN)
    assert test.held == 0 and test.reason == "Gambar kamera terputus"


def test_progress_status_for_dashboard():
    _, test = feed([(OPEN, 1.6)], 10)
    status = test.status()
    assert status["hold_s"] == 3.0 and status["held_s"] == pytest.approx(1.5, abs=0.11)
    assert status["progress"] == pytest.approx(0.5, abs=0.04) and not status["passed"] and status["reason"] is None


def alarm():
    return Alarm(StateFilter(3, 0.6), window_s=3.0, grace_s=10.0, closure_s=0.5)


def test_alarm_holds_bahaya_until_released():
    a = alarm()
    assert a.decide(1, BAHAYA) == (2, 2, True)
    for now in range(2, 8):
        assert a.decide(now, SAFE)[1] == 2
    assert a.held
    response, state = a.release(8)
    assert response == 7 and state == 0 and not a.active


def test_release_drops_bahaya_to_lelah_at_most_and_clears_votes():
    a = alarm()
    a.decide(1, BAHAYA)
    a.decide(2, BAHAYA)
    assert not a.held
    assert a.release(3) == (2, 1)
    assert len(a.filter.history) == 0


def test_windows_with_data_from_before_release_are_ignored():
    a = alarm()
    a.decide(1, BAHAYA)
    a.release(5)
    assert a.decide(6, BAHAYA, closure_s=2.0)[1:] == (1, False)
    assert a.decide(7.9, BAHAYA, closure_s=2.0)[1:] == (1, False)
    assert len(a.filter.history) == 0


def test_grace_blocks_bahaya_without_new_eye_closure():
    a = alarm()
    a.decide(1, BAHAYA)
    a.release(5)
    for now in range(9, 15):
        _, state, entered = a.decide(now, BAHAYA, closure_s=0.3)
        assert state <= 1 and not entered
    assert a.in_grace(14.9) and not a.in_grace(15.0)


def test_grace_still_allows_lelah():
    a = alarm()
    a.decide(1, BAHAYA)
    a.release(5)
    states = [a.decide(now, LELAH, closure_s=0.0)[1] for now in range(9, 12)]
    assert states[-1] == 1


@pytest.mark.parametrize("closure", [0.8, 2.0])
def test_new_eye_closure_in_grace_lets_bahaya_back(closure):
    a = alarm()
    a.decide(1, BAHAYA)
    a.release(5)
    assert a.decide(9, BAHAYA, closure_s=0.2)[2] is False
    assert a.decide(10, BAHAYA, closure_s=closure) == (2, 2, True)


def test_bahaya_returns_normally_after_grace():
    a = alarm()
    a.decide(1, BAHAYA)
    a.release(5)
    assert a.decide(14, BAHAYA, closure_s=0.0)[2] is False
    assert a.decide(15.5, BAHAYA, closure_s=0.0)[2] is True


def test_entering_bahaya_comes_only_from_model_output():
    a = alarm()
    for now in range(10):
        assert a.decide(now, [0.5, 0.45, 0.05])[1] == 0
    assert not a.active
