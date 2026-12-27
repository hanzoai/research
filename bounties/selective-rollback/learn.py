"""Small online classifiers for the selective rollback experiment."""

from dataclasses import dataclass
from random import Random

PAIRS = 8
DIM = 3 * PAIRS + 1
METHODS = ("frozen", "retrieval", "memory", "fast", "adapt")


@dataclass(frozen=True)
class Example:
    key: int
    x: tuple
    label: int


def tasks(seed):
    """Two sets of keys, paired by a shared feature. Only view zero is written."""
    rng = Random(seed)
    labels = [-1, 1] * PAIRS
    rng.shuffle(labels)
    groups = [[], []]
    for key, label in enumerate(labels):
        x = [0.0] * DIM
        x[-1] = rng.choice((-0.25, 0.25))
        views = []
        for shift in (0.0, -0.5, 0.5):
            x[key % PAIRS] = 1.0 + shift
            x[PAIRS + key] = 1.0 - shift
            views.append(Example(key, tuple(x), label))
        groups[key // PAIRS].append(views)
    return groups


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def empty(method):
    if method == "memory":
        return {}
    if method in ("fast", "adapt"):
        return (0.0,) * DIM
    return ()


def score(method, state, q):
    prior = q.x[-1]
    if method == "retrieval" and state:
        # All write vectors have the same norm. Prefer the latest equal match.
        return max(reversed(state), key=lambda e: dot(e.x, q.x)).label
    if method == "memory":
        return state.get(q.key, prior)
    if method in ("fast", "adapt"):
        return prior + dot(state, q.x)
    return prior


def write(method, state, e):
    """Return a new state and a receipt for removing this write."""
    if method == "frozen":
        return state, None
    if method == "memory":
        return {**state, e.key: e.label}, (e.key, state.get(e.key))
    if method == "retrieval":
        return (*state, e), len(state)
    # Associative write vs. one normalized gradient step on squared error.
    target = e.label if method == "fast" else e.label - score(method, state, e)
    scale = target / dot(e.x, e.x)
    delta = tuple(scale * x for x in e.x)
    return tuple(w + d for w, d in zip(state, delta)), delta


def undo(method, state, receipt):
    """One withdrawn write. No later write targets the same key."""
    if method == "frozen":
        return state
    if method == "memory":
        key, old = receipt
        restored = state.copy()
        if old is None:
            del restored[key]
        else:
            restored[key] = old
        return restored
    if method == "retrieval":
        return state[:receipt] + state[receipt + 1:]
    return tuple(w - d for w, d in zip(state, receipt))
