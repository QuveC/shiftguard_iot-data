import math
from collections import Counter, deque


def vote(history, current, length):
    top, count = Counter(history).most_common(1)[0]
    return top if count >= length // 2 + 1 else current


def top_class(proba):
    return max(range(len(proba)), key=lambda i: proba[i])


class StateFilter:
    def __init__(self, vote_length=3, bahaya_threshold=0.6):
        self.length = vote_length
        self.history = deque(maxlen=vote_length)
        self.threshold = bahaya_threshold
        self.state = 0

    def update(self, proba, allow_bahaya=True):
        pred = top_class(proba)
        self.history.append(pred if allow_bahaya else min(pred, 1))
        if allow_bahaya and proba[2] >= self.threshold:
            self.state = 2
        else:
            self.state = vote(self.history, self.state, self.length)
        return pred, self.state

    def reset(self, state):
        self.history.clear()
        self.state = state


class Alarm:
    def __init__(self, state_filter, window_s=3.0, grace_s=10.0, closure_s=0.5):
        self.filter = state_filter
        self.window_s = window_s
        self.grace_s = grace_s
        self.closure_s = closure_s
        self.active = False
        self.since = None
        self.released_at = -math.inf
        self.grace_until = -math.inf
        self.reclosed = False

    @property
    def held(self):
        return self.active and self.filter.state != 2

    def in_grace(self, now):
        return now < self.grace_until

    def decide(self, now, proba, closure_s=None):
        if self.active:
            pred, _ = self.filter.update(proba)
            return pred, 2, False
        if now - self.window_s < self.released_at:
            return top_class(proba), self.filter.state, False
        if self.in_grace(now):
            if closure_s is not None and closure_s > self.closure_s:
                self.reclosed = True
            if not self.reclosed:
                pred, state = self.filter.update(proba, allow_bahaya=False)
                return pred, state, False
        pred, state = self.filter.update(proba)
        if state == 2:
            self.active, self.since = True, now
            return pred, 2, True
        return pred, state, False

    def release(self, now):
        response = now - self.since
        state = min(self.filter.state, 1)
        self.active, self.since = False, None
        self.released_at, self.grace_until, self.reclosed = now, now + self.grace_s, False
        self.filter.reset(state)
        return response, state
