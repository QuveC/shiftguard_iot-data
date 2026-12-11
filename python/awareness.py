from collections import deque

from common import EYE_CLOSED_RATIO


class BlinkTest:
    def __init__(self, base_ear, blinks=2, within_s=2.0, fast_blink_s=0.4, open_ratio=0.85):
        self.closed_below = base_ear * EYE_CLOSED_RATIO
        self.open_above = base_ear * open_ratio
        self.needed = blinks
        self.within_s = within_s
        self.fast_blink_s = fast_blink_s
        self.reset()

    def reset(self):
        self.ready = False
        self.closed_at = None
        self.blinks = deque()

    def update(self, now, metrics):
        if metrics is None:
            self.reset()
            return False
        ear = metrics[0]
        if ear < self.closed_below:
            if not self.ready:
                return False
            if self.closed_at is None:
                self.closed_at = now
            elif now - self.closed_at >= self.fast_blink_s:
                self.blinks.clear()
            return False
        if ear < self.open_above:
            return False
        if self.closed_at is not None:
            start, self.closed_at = self.closed_at, None
            if now - start < self.fast_blink_s:
                self.blinks.append((start, now))
            else:
                self.blinks.clear()
        self.ready = True
        while self.blinks and now - self.blinks[0][0] > self.within_s:
            self.blinks.popleft()
        return len(self.blinks) >= self.needed
