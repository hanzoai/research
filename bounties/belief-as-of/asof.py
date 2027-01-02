"""Two clocks for a synthetic platform board. No model or network is used."""
# SPDX-License-Identifier: MIT OR Apache-2.0

import json
from typing import NamedTuple

WIDTH = 4
GAP = "history unavailable"  # None means there really was no evidence yet.


class Report(NamedTuple):
    tenant: int
    train: int
    effective: int
    source: int  # camera = 0, dispatcher = 1
    revision: int
    platform: int


class Evidence(NamedTuple):
    platform: int
    source: int
    effective: int
    revision: int
    arrival: int  # unique first receipt, local to this stream


def check_cutoff(cutoff, size):
    if type(cutoff) is not int or not 0 <= cutoff <= size:
        raise ValueError("cutoff must be a prefix length of this stream")


class Replay:
    """Reference implementation. Rebuild a board using only a journal prefix."""

    def __init__(self):
        self.events = []

    def add(self, report):
        self.events.append(report)

    def board(self, tenant, board, when, cutoff):
        check_cutoff(cutoff, len(self.events))
        rows = [None] * WIDTH
        ranks = [None] * WIDTH
        for pos in range(cutoff):
            r = self.events[pos]
            if r.tenant != tenant or r.train // WIDTH != board or r.effective > when:
                continue
            slot = r.train % WIDTH
            rank = (r.effective, r.source, r.revision)
            if ranks[slot] is None or rank > ranks[slot]:
                ranks[slot] = rank
                rows[slot] = Evidence(
                    r.platform, r.source, r.effective, r.revision, pos + 1
                )
        return rows


class History:
    """A report updates one source of one departure. Boards read four cells."""

    def __init__(self, depth=None, *, hindsight=False):
        if depth is not None and (type(depth) is not int or depth < 1):
            raise ValueError("depth must be positive")
        self.depth = depth
        self.hindsight = hindsight
        self.count = 0
        self.cells = {}

    def add(self, r):
        self.count += 1
        sources = self.cells.setdefault((r.tenant, r.train), {})
        _, history = sources.setdefault((r.effective, r.source), (self.count, []))
        if history and r.revision <= history[-1][1]:
            return  # Exact duplicate or stale revision. Preserve the first arrival.
        history.append((self.count, r.revision, r.platform))
        if self.depth is not None and len(history) > self.depth:
            del history[0]

    def lookup(self, tenant, train, when, cutoff):
        sources = self.cells.get((tenant, train), {})
        key = max(
            (
                k
                for k, (first, _) in sources.items()
                if k[0] <= when and first <= cutoff
            ),
            default=None,
        )
        if key is None:
            return None
        effective, source = key
        for pos, rev, platform in reversed(sources[key][1]):
            if pos <= cutoff:
                return Evidence(platform, source, effective, rev, pos)
        # The winning source existed then, but its eligible revisions were evicted.
        # Falling back to an older camera observation would invent an answer.
        return GAP

    def board(self, tenant, board, when, cutoff):
        check_cutoff(cutoff, self.count)
        if self.hindsight:
            cutoff = self.count
        return [
            self.lookup(tenant, board * WIDTH + slot, when, cutoff)
            for slot in range(WIDTH)
        ]

    def snapshot(self):
        rows = [
            [*cell, *key, first, history]
            for cell, sources in self.cells.items()
            for key, (first, history) in sources.items()
        ]
        return json.dumps([self.count, self.depth, self.hindsight, rows])

    @classmethod
    def restore(cls, data):
        count, depth, hindsight, rows = json.loads(data)
        obj = cls(depth, hindsight=hindsight)
        obj.count = count
        for t, train, effective, source, first, entries in rows:
            slot = obj.cells.setdefault((t, train), {})
            slot[effective, source] = first, list(map(tuple, entries))
        return obj
