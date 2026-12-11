import pytest

from awareness import BlinkTest
from status import Alarm, StateFilter

BASE = 0.30
OPEN, CLOSED, HALF = BASE, BASE * 0.5, BASE * 0.78
SAFE, BAHAYA = [0.9, 0.08, 0.02], [0.05, 0.15, 0.8]


def feed(pattern, fps=30):
    test, t, passed_at = BlinkTest(BASE), 0.0, None
    for ear, seconds in pattern:
        for _ in range(round(seconds * fps)):
            if test.update(t, None if ear is None else (ear, 0.1, 0.4)) and passed_at is None:
                passed_at = t
            t += 1 / fps
    return passed_at


def blink(duration=0.2, gap=0.3):
    return [(CLOSED, duration), (OPEN, gap)]


def test_two_fast_blinks_pass():
    assert feed([(OPEN, 0.5)] + blink() + blink()) == pytest.approx(1.2, abs=0.05)


def test_slow_blinks_fail():
    assert feed([(OPEN, 0.5)] + blink(0.6) + blink(0.6)) is None


def test_one_blink_is_not_enough():
    assert feed([(OPEN, 0.5)] + blink() + [(OPEN, 2.0)]) is None


def test_blinks_too_far_apart_fail():
    assert feed([(OPEN, 0.5)] + blink(gap=2.5) + blink()) is None


def test_eyes_must_open_normally_between_blinks():
    assert feed([(OPEN, 0.5), (CLOSED, 0.15), (HALF, 0.3), (CLOSED, 0.15), (OPEN, 0.5)]) is None


def test_face_lost_resets_progress():
    assert feed([(OPEN, 0.5)] + blink() + [(None, 0.3)] + blink() + [(OPEN, 1.0)]) is None


def test_eyes_closed_at_start_do_not_count_as_blink():
    assert feed([(CLOSED, 0.2), (OPEN, 0.3)] + blink() + [(OPEN, 1.0)]) is None
    assert feed([(CLOSED, 2.0), (OPEN, 0.3)] + blink() + blink()) is not None


def test_slow_closure_clears_earlier_fast_blink():
    assert feed([(OPEN, 0.5)] + blink() + blink(0.8) + blink() + [(OPEN, 0.5)]) is None


def alarm():
    return Alarm(StateFilter(3, 0.6), window_s=3.0)


def test_alarm_holds_bahaya_until_released():
    a = alarm()
    assert a.decide(1, BAHAYA) == (2, 2, True)
    for now in range(2, 8):
        assert a.decide(now, SAFE)[1] == 2
    assert a.held
    response, state = a.release(8)
    assert response == 7 and state == 0 and not a.active


def test_release_drops_bahaya_to_lelah_at_most():
    a = alarm()
    a.decide(1, BAHAYA)
    a.decide(2, BAHAYA)
    assert not a.held
    assert a.release(3) == (2, 1)


def test_windows_overlapping_release_cannot_trigger_again():
    a = alarm()
    a.decide(1, BAHAYA)
    a.release(5)
    assert a.decide(6, BAHAYA)[1:] == (1, False)
    assert a.decide(7.9, BAHAYA)[1:] == (1, False)
    assert a.decide(8.1, BAHAYA)[1:] == (2, True)


def test_entering_bahaya_comes_only_from_model_output():
    a = alarm()
    for now in range(10):
        assert a.decide(now, [0.5, 0.45, 0.05])[1] == 0
    assert not a.active
