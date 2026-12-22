"""MDS(init='classical_mds', n_init=1) ignores n_components and returns 2 columns."""
import math


def _points(n, dim):
    # Deterministic, well-spread points: a simple lattice-like pattern.
    return [[math.sin(1.7 * i + 0.9 * j) + 0.3 * j for j in range(dim)] for i in range(n)]


def cases():
    return [
        ("classical_mds, n_init=1, n_components=3", True,
         {"n": 12, "dim": 5, "n_components": 3, "init": "classical_mds", "n_init": 1}),
        ("classical_mds, n_init=1, n_components=4", True,
         {"n": 15, "dim": 6, "n_components": 4, "init": "classical_mds", "n_init": 1}),
        ("classical_mds, n_init=1, n_components=5", True,
         {"n": 20, "dim": 8, "n_components": 5, "init": "classical_mds", "n_init": 1}),
        ("classical_mds, n_init=1, n_components=2 is the default width", False,
         {"n": 12, "dim": 5, "n_components": 2, "init": "classical_mds", "n_init": 1}),
        ("random init, n_init=1, n_components=3", False,
         {"n": 12, "dim": 5, "n_components": 3, "init": "random", "n_init": 1}),
        ("random init, n_init=1, n_components=4", False,
         {"n": 15, "dim": 6, "n_components": 4, "init": "random", "n_init": 1}),
    ]


def observed(p):
    import numpy as np
    from sklearn.manifold import MDS

    X = np.array(_points(p["n"], p["dim"]))
    model = MDS(init=p["init"], n_components=p["n_components"],
                n_init=p["n_init"], random_state=0)
    return int(model.fit_transform(X).shape[1])


def expected(p):
    # MDS(n_components=k).fit_transform(X) returns an embedding of shape
    # (n_samples, k): the documented contract of the n_components parameter is
    # "Number of dimensions in which to immerse the dissimilarities."
    return p["n_components"]
