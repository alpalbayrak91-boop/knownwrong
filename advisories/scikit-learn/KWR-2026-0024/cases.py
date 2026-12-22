"""MDS(init='classical_mds', n_init=1) ignores n_components > 2 and returns 2 columns."""
import math


def _points(n, dim):
    # Deterministic, well-spread points with nonzero pairwise distances.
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
    model = MDS(n_components=p["n_components"], n_init=p["n_init"], random_state=0)

    # Older, unaffected releases have no MDS init parameter. Detect that public
    # parameter rather than passing an unknown keyword; those releases retain
    # their random default and simply satisfy the usual output-shape contract.
    if "init" in model.get_params():
        model.set_params(init=p["init"])

    return int(model.fit_transform(X).shape[1])


def expected(p):
    # n_components is documented as the "Number of dimensions in which to
    # immerse the dissimilarities", so fit_transform returns an array of shape
    # (n_samples, n_components), independently of the initialization method.
    return p["n_components"]
