"""Dynamic truck hypergraphs from categorical travel states, Eqs. (1)–(4)."""

import numpy as np
from scipy import sparse


def categorical_dtw(a, b):
    previous = np.full(len(b) + 1, np.inf)
    previous[0] = 0
    for state in a:
        current = np.full_like(previous, np.inf)
        for j, other in enumerate(b, start=1):
            current[j] = int(state != other) + min(previous[j - 1], previous[j], current[j - 1])
        previous = current
    return previous[-1]


def truck_hypergraphs(states, *, window=48, stride=2, neighbors=8):
    """Yield full-window bounds and sparse CSR node-by-hyperedge incidences."""
    states = np.asarray(states)
    if states.ndim != 2 or not np.isin(states, np.arange(-2, 9)).all():
        raise ValueError("Expected [nodes, time] truck activity states in [-2, 8]")
    n, steps = states.shape
    if not 1 <= window <= steps or stride < 1 or not 1 <= neighbors < n:
        raise ValueError("Invalid window, stride, or neighbor count")
    for start in range(0, steps - window + 1, stride):
        stop = start + window
        x = states[:, start:stop]
        distances = np.full((n, n), np.inf)
        for i in range(n):
            for j in range(i + 1, n):
                distances[i, j] = distances[j, i] = categorical_dtw(x[i], x[j])
        nearest = np.argsort(distances, axis=1, kind="stable")[:, :neighbors]
        rows = np.concatenate((np.arange(n), nearest.ravel()))
        cols = np.concatenate((np.arange(n), np.repeat(np.arange(n), neighbors)))
        incidence = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
        yield (start, stop), incidence
