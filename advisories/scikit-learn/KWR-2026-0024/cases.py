"""MDS(init='classical_mds', n_init=1) ignores n_components != 2 (both k=1 and k>=3) and returns 2 columns."""
import math


def _points(n, dim):
    return [[math.sin(1.7 * (i + 1) * (j + 1)) + 0.3 * j + 0.1 * i for j in range(dim)] for i in range(n)]


def cases():
    return [
        ("classical_mds, n_components=1 (k < 2), fit_transform", True, {
            "n": 10, "dim": 5, "n_components": 1, "init": "classical_mds", "n_init": 1,
            "fn": "fit_transform", "metric_mds": True, "metric": "euclidean",
            "dtype": "float64", "fit_init": False,
        }),
        ("classical_mds, n_components=3, fit().embedding_", True, {
            "n": 12, "dim": 5, "n_components": 3, "init": "classical_mds", "n_init": 1,
            "fn": "fit", "metric_mds": True, "metric": "manhattan",
            "dtype": "float32", "fit_init": False,
        }),
        ("classical_mds, n_components=4, non-metric MDS, precomputed", True, {
            "n": 12, "dim": 6, "n_components": 4, "init": "classical_mds", "n_init": 1,
            "fn": "fit_transform", "metric_mds": False, "metric": "precomputed",
            "dtype": "float64", "fit_init": False,
        }),
        ("classical_mds, n_components=2 matches default ClassicalMDS width", False, {
            "n": 10, "dim": 5, "n_components": 2, "init": "classical_mds", "n_init": 1,
            "fn": "fit_transform", "metric_mds": True, "metric": "euclidean",
            "dtype": "float64", "fit_init": False,
        }),
        ("random init, n_components=1", False, {
            "n": 10, "dim": 5, "n_components": 1, "init": "random", "n_init": 1,
            "fn": "fit_transform", "metric_mds": True, "metric": "euclidean",
            "dtype": "float64", "fit_init": False,
        }),
        ("classical_mds, n_components=3 with explicit fit-time init array", False, {
            "n": 10, "dim": 5, "n_components": 3, "init": "classical_mds", "n_init": 1,
            "fn": "fit_transform", "metric_mds": True, "metric": "euclidean",
            "dtype": "float64", "fit_init": True,
        }),
    ]


def _prepare_input(p):
    import numpy as np
    from sklearn.metrics import pairwise_distances

    pts = _points(p["n"], p["dim"])
    dt_name = p.get("dtype", "float64")
    if p.get("metric", "euclidean") == "precomputed":
        D = pairwise_distances(np.asarray(pts, dtype=np.float64))
        X = D.astype(np.float32) if dt_name == "float32" else D
    elif dt_name == "float32":
        X = np.asarray(pts, dtype=np.float32)
    elif dt_name == "int64":
        X = np.round(np.asarray(pts, dtype=np.float64) * 20.0).astype(np.int64)
    elif dt_name == "list":
        X = pts
    else:
        X = np.asarray(pts, dtype=np.float64)

    init_arr = None
    if p.get("fit_init"):
        init_arr = np.asarray(
            [[math.cos(0.5 * i + 0.7 * c) for c in range(p["n_components"])] for i in range(p["n"])],
            dtype=np.float64,
        )
    return X, init_arr


def observed(p):
    import numpy as np
    from sklearn.manifold import MDS
    from sklearn.metrics import pairwise_distances

    X, init_arr = _prepare_input(p)
    model = MDS(n_components=p["n_components"], n_init=p["n_init"], random_state=0)
    params = model.get_params()
    met = p.get("metric", "euclidean")
    if "metric_mds" in params:
        model.set_params(init=p["init"], metric_mds=p.get("metric_mds", True), metric=met)
    else:
        if met == "manhattan":
            X = pairwise_distances(np.asarray(X, dtype=np.float64), metric="manhattan")
            met = "precomputed"
        model.set_params(metric=p.get("metric_mds", True), dissimilarity=met)

    if p.get("fn", "fit_transform") == "fit":
        model.fit(X, init=init_arr)
        emb = model.embedding_
    else:
        emb = model.fit_transform(X, init=init_arr)
    return [int(emb.shape[0]), int(emb.shape[1])]


def expected(p):
    return [p["n"], p["n_components"]]
