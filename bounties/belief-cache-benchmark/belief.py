# SPDX-License-Identifier: MIT OR Apache-2.0
"""Bounded evidence caches on a fixed sensor -> room -> zone graph."""

import json
from pathlib import Path

TRACE = json.loads(Path(__file__).with_name("trace.json").read_text(encoding="utf-8"))
SOURCES = TRACE["sources"]
ZONE = 8
MODES = ("full", "local", "empty", "guard")


def rank(row, source):
    """Higher magnitude wins. Lower source index breaks ties."""
    return abs(row[source][1]), -source


def ordered(row, candidates):
    return sorted((s for s in candidates if row[s][1]),
                  key=lambda s: rank(row, s), reverse=True)


def belief(row, ids):
    if not ids:
        return [0, None, None]
    source = ids[0]
    timestamp, score = row[source]
    return [score, SOURCES[source], timestamp]


class Graph:
    """Two tenants reuse the same room and source IDs. Scores of zero withdraw."""

    def __init__(self, rooms, mode):
        if mode not in MODES or rooms < ZONE or rooms % ZONE:
            raise ValueError("invalid mode or rooms per tenant")
        self.rooms, self.mode, self.refills = rooms, mode, 0
        self.rows = [
            [[0 if value else -1, value] for value in TRACE["initial_scores"]]
            for _ in range(2 * rooms)
        ]
        self.zones = [0] * (len(self.rows) // ZONE)
        self.views = [None] * len(self.rows)
        if mode in ("empty", "guard"):
            self.cache = [[] for _ in self.rows]
            if mode == "guard":
                self.bound = [0] * len(self.rows)
        self._rebuild()

    def _fill(self, i, ids):
        self.cache[i] = ids[:2]
        if self.mode == "guard":
            self.bound[i] = abs(self.rows[i][ids[2]][1]) if len(ids) > 2 else 0

    def _rebuild(self):
        self.zones = [0] * len(self.zones)
        for i, row in enumerate(self.rows):
            ids = ordered(row, range(len(row)))
            if self.mode in ("empty", "guard"):
                self._fill(i, ids)
            self.views[i] = belief(row, ids)
            self.zones[i // ZONE] += self.views[i][0] > 0

    def apply(self, tenant, room, source, timestamp, score):
        if tenant not in (0, 1) or not 0 <= room < self.rooms:
            raise ValueError("invalid tenant or room")
        i = tenant * self.rooms + room
        row = self.rows[i]
        s = SOURCES.index(source)
        if timestamp <= row[s][0]:
            return False
        row[s] = [timestamp, score]  # Retain the timestamp even on withdrawal.
        if self.mode == "full":
            self._rebuild()
            return True

        old = self.views[i][0] > 0
        if self.mode == "local":
            ids = ordered(row, range(len(row)))
        else:
            ids = self._update_cache(i, s)
        self.views[i] = belief(row, ids)
        self.zones[i // ZONE] += (self.views[i][0] > 0) - old
        return True

    def _update_cache(self, i, s):
        row = self.rows[i]
        candidates = set(self.cache[i])
        candidates.add(s)
        ids = ordered(row, candidates)
        if self.mode == "guard" and len(ids) > 2:
            self.bound[i] = max(self.bound[i], abs(row[ids[2]][1]))
        refill = not ids or (
            self.mode == "guard" and abs(row[ids[0]][1]) <= self.bound[i]
        )
        if refill:
            self.refills += 1
            self._fill(i, ordered(row, range(len(row))))
        else:
            self.cache[i] = ids[:2]

        return self.cache[i]

    def checkpoint(self):
        return json.dumps(vars(self), separators=(",", ":"))

    @classmethod
    def restore(cls, snapshot):
        graph = cls.__new__(cls)
        vars(graph).update(json.loads(snapshot))
        return graph
