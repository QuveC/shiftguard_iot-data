import random

import pytest

from common import WINDOW_S, WindowBuilder
from fakes import BASE_EAR, BASE_PITCH
from features import SlidingWindow


def stream(seed, seconds=40.0, fps=12):
    rng = random.Random(seed)
    t, closed_until, yawn_until, samples = 0.0, -1.0, -1.0, []
    while t < seconds:
        if rng.random() < 0.01:
            closed_until = t + rng.uniform(0.2, 4.0)
        if rng.random() < 0.006:
            yawn_until = t + rng.uniform(1.0, 3.0)
        if rng.random() < 0.03:
            metrics = None
        else:
            ear = BASE_EAR * (0.5 if t < closed_until else 1.0) + rng.gauss(0, 0.01)
            metrics = (ear, 0.8 if t < yawn_until else 0.1, BASE_PITCH + rng.gauss(0, 0.02))
        samples.append((t, metrics))
        t += rng.uniform(0.8, 1.2) / fps
    return samples


@pytest.mark.parametrize("seed", range(6))
def test_same_as_recorder_when_step_equals_window(seed):
    builder = WindowBuilder(BASE_EAR, BASE_PITCH)
    sliding = SlidingWindow(BASE_EAR, BASE_PITCH, step_s=WINDOW_S)
    expected, got = [], []
    for now, metrics in stream(seed):
        result = builder.add(now, metrics)
        if result is not None:
            expected.append(result)
        got.extend(sliding.add(now, metrics))
    assert len(expected) >= 10
    assert got == expected


def test_one_window_per_second():
    sliding = SlidingWindow(BASE_EAR, BASE_PITCH, step_s=1.0)
    windows = [w for now, m in stream(1, seconds=30.0) for w in sliding.add(now, m)]
    assert 24 <= len(windows) <= 28


def test_closure_carried_into_later_window():
    sliding = SlidingWindow(BASE_EAR, BASE_PITCH, step_s=1.0)
    results = []
    for i in range(120):
        now = i / 10
        ear = BASE_EAR * 0.5 if 1.0 <= now < 6.0 else BASE_EAR
        results.extend(sliding.add(now, (ear, 0.1, BASE_PITCH)))
    carried = {round(w["closure_carry_s"], 1) for w in results}
    assert {1.0, 2.0, 3.0, 4.0} <= carried
    assert results[-1]["closure_carry_s"] == 0.0


def test_gap_in_frames_emits_all_due_windows():
    sliding = SlidingWindow(BASE_EAR, BASE_PITCH, step_s=1.0)
    for i in range(40):
        sliding.add(i / 10, (BASE_EAR, 0.1, BASE_PITCH))
    assert len(sliding.add(6.5, (BASE_EAR, 0.1, BASE_PITCH))) >= 2
