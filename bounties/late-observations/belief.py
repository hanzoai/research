"""One event-time history per (tenant, entity). Each slot holds its latest revision."""

from typing import NamedTuple

GAIN = {"camera": 0.5, "beam": 0.25}


class Reading(NamedTuple):
    revision: int
    source: str
    value: int | None  # A missing or retracted reading has no effect.


def replay(events, p=0.5):
    for _, source, value in events:
        if value is not None:
            p += GAIN[source] * (value - p)
    return p


class Full:
    def __init__(self, events):
        self.events = list(events)
        self.p = replay(events)

    def update(self, tick, reading):
        if not 0 <= tick < len(self.events):
            raise IndexError(tick)
        if reading.revision > self.events[tick].revision:
            self.events[tick] = reading
            self.p = self.recompute(tick)
        return self.p

    def recompute(self, tick):
        return replay(self.events)


class Window(Full):
    """Freeze the earlier prefix and only replay corrections in the last 16 slots."""

    def __init__(self, events):
        super().__init__(events)
        self.start = max(0, len(events) - 16)
        self.prior = replay(events[: self.start])

    def recompute(self, tick):
        if tick < self.start:
            return self.p
        return replay(self.events[self.start :], self.prior)


def transform(event):
    if event.value is None:
        return (1.0, 0.0)
    gain = GAIN[event.source]
    return (1 - gain, gain * event.value)


def compose(earlier, later):
    """Apply the earlier interval first. Reversing these changes the prediction."""
    a, b = earlier
    c, d = later
    return c * a, c * b + d


class Tree(Full):
    def __init__(self, events):
        self.events = list(events)
        self.base = 1 << (len(events) - 1).bit_length()
        self.nodes = [(1.0, 0.0)] * (2 * self.base)
        for i, event in enumerate(events, self.base):
            self.nodes[i] = transform(event)
        for i in reversed(range(1, self.base)):
            self._merge(i)
        self.p = self._estimate()

    def _merge(self, i):
        self.nodes[i] = compose(self.nodes[2 * i], self.nodes[2 * i + 1])

    def _estimate(self):
        a, b = self.nodes[1]
        return a * 0.5 + b

    def recompute(self, tick):
        i = self.base + tick
        self.nodes[i] = transform(self.events[tick])
        while i > 1:
            i //= 2
            self._merge(i)
        return self._estimate()
