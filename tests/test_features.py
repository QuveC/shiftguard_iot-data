import random

import pytest

from common import CLOSURE_CARRY_MAX_S, WINDOW_S, WindowBuilder, extract_window

FPS = 20
DT = 1 / FPS
BASE_EAR, BASE_PITCH = 0.30, 0.40
OPEN = (0.30, 0.10, 0.40)
CLOSED = (0.08, 0.10, 0.40)
YAWN = (0.28, 0.80, 0.40)


def feed(frames):
    builder = WindowBuilder(BASE_EAR, BASE_PITCH)
    windows = []
    for i, metrics in enumerate(frames):
        result = builder.add(i * DT, metrics)
        if result:
            windows.append(result)
    return windows


def seconds(metrics, s):
    return [metrics] * round(s * FPS)


def test_closure_inside_window():
    w = feed(seconds(OPEN, 1) + seconds(CLOSED, 1.2) + seconds(OPEN, 0.8) + [OPEN])[0]
    assert w["perclos"] == pytest.approx(24 / 60)
    assert w["longest_closure_s"] == pytest.approx(1.2)
    assert w["closure_carry_s"] == 0
    assert w["blink_count"] == 0


def test_closure_across_windows():
    w1, w2, w3 = feed(seconds(OPEN, 2) + seconds(CLOSED, 5) + seconds(OPEN, 2) + [OPEN])
    assert w1["longest_closure_s"] == pytest.approx(1.0)
    assert w1["closure_carry_s"] == 0
    assert w2["longest_closure_s"] == pytest.approx(WINDOW_S)
    assert w2["closure_carry_s"] == pytest.approx(1.0)
    assert w3["longest_closure_s"] == pytest.approx(1.0)
    assert w3["closure_carry_s"] == pytest.approx(4.0)
    assert [w["blink_count"] for w in (w1, w2, w3)] == [0, 0, 0]


def test_long_closure_carry_is_capped_and_longest_stays_in_window():
    windows = feed(seconds(CLOSED, 18) + [OPEN])
    assert max(w["longest_closure_s"] for w in windows) <= WINDOW_S + 1e-9
    assert windows[-1]["closure_carry_s"] == CLOSURE_CARRY_MAX_S
    assert windows[0]["closure_carry_s"] == 0


def test_short_blinks_counted():
    frames = seconds(OPEN, 3)
    for start in (10, 25, 45):
        frames[start:start + 3] = [CLOSED] * 3
    w = feed(frames + [OPEN])[0]
    assert w["blink_count"] == 3
    assert w["longest_closure_s"] == pytest.approx(0.15)


def test_blink_across_boundary_counted_once_in_window_where_it_ends():
    frames = seconds(OPEN, 6)
    frames[58:62] = [CLOSED] * 4
    w1, w2 = feed(frames + [OPEN])
    assert w1["blink_count"] == 0
    assert w2["blink_count"] == 1
    assert w2["closure_carry_s"] == pytest.approx(0.1)


def test_slow_closure_not_a_blink():
    frames = seconds(OPEN, 3)
    frames[10:32] = [CLOSED] * 22
    w = feed(frames + [OPEN])[0]
    assert w["blink_count"] == 0
    assert w["longest_closure_s"] == pytest.approx(1.1)


def test_yawn_across_boundary():
    w1, w2 = feed(seconds(OPEN, 2) + seconds(YAWN, 2) + seconds(OPEN, 2) + [OPEN])
    assert (w1["yawn"], w2["yawn"]) == (0, 1)


def test_no_face_breaks_closure_and_lowers_face_ratio():
    w = feed(seconds(CLOSED, 1) + seconds(None, 1) + seconds(CLOSED, 1) + [OPEN])[0]
    assert w["face_ratio"] == pytest.approx(2 / 3)
    assert w["longest_closure_s"] == pytest.approx(1.0)
    assert w["perclos"] == 1.0


def test_window_without_face():
    w = extract_window([(i * DT, None) for i in range(60)], 3.0, BASE_EAR, BASE_PITCH)
    assert w["face_ratio"] == 0
    assert w["ear_mean"] is None


@pytest.mark.parametrize("seed", range(20))
def test_perclos_and_longest_closure_consistent(seed):
    rng = random.Random(seed)
    frames = []
    while len(frames) < 600:
        frames += [rng.choice([OPEN, CLOSED, CLOSED, None, YAWN])] * rng.randint(1, 80)
    for w in feed(frames):
        if w["ear_mean"] is None:
            continue
        assert (w["perclos"] == 0) == (w["longest_closure_s"] == 0)
        assert 0 <= w["longest_closure_s"] <= WINDOW_S
        assert 0 <= w["closure_carry_s"] <= CLOSURE_CARRY_MAX_S
        if w["closure_carry_s"] > 0:
            assert w["perclos"] > 0
