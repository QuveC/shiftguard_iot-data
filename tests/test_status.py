from readiness import ISTIRAHAT, KURANG_FIT, SIAP, verdict
from status import StateFilter, vote

SAFE = [0.8, 0.15, 0.05]
LELAH = [0.2, 0.7, 0.1]
RULES = {"siap_safe_min": 0.9, "kurang_fit_lelah_min": 0.2, "istirahat_lelah_min": 0.5}


def run(filter_, probas):
    return [filter_.update(p)[1] for p in probas]


def test_vote_needs_majority_of_window():
    assert vote([1, 1, 0], 0, 3) == 1
    assert vote([1], 0, 3) == 0
    assert vote([0, 1, 2], 1, 3) == 1


def test_majority_of_last_three_predictions():
    assert run(StateFilter(3, 0.6), [LELAH, LELAH, SAFE, SAFE]) == [0, 1, 1, 0]


def test_bahaya_threshold_overrides_vote():
    filter_ = StateFilter(3, 0.6)
    assert filter_.update([0.3, 0.05, 0.65]) == (2, 2)


def test_bahaya_below_threshold_still_needs_majority():
    assert run(StateFilter(3, 0.6), [[0.25, 0.2, 0.55], [0.25, 0.2, 0.55]]) == [0, 2]


def test_state_released_only_by_majority():
    filter_ = StateFilter(3, 0.6)
    filter_.update([0.1, 0.1, 0.8])
    assert run(filter_, [SAFE, SAFE]) == [2, 0]


def test_readiness_verdicts():
    assert verdict(95, 5, 0, RULES) == SIAP
    assert verdict(75, 25, 0, RULES) == KURANG_FIT
    assert verdict(85, 15, 0, RULES) == KURANG_FIT
    assert verdict(97, 0, 3, RULES) == ISTIRAHAT
    assert verdict(45, 55, 0, RULES) == ISTIRAHAT
