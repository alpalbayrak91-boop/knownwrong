import math
import random


def sample(rng: random.Random):
    n_components = rng.choice([1, 1, 2, 3, 4, 5])
    dim = rng.randint(max(2, n_components), 7)
    n = rng.randint(dim + 2, dim + 5)
    init = rng.choice(["classical_mds", "classical_mds", "random"])
    # n_init > 1 is also affected and fails silently without a distinguishing warning
    n_init = rng.choice([1, 1, 2])
    fn = rng.choice(["fit", "fit_transform"])
    metric_mds = rng.choice([True, False])
    metric = (
        rng.choice(["euclidean", "manhattan", "precomputed"])
        if n_components <= 3 and dim >= n_components + 2
        else rng.choice(["euclidean", "precomputed"])
    )
    dtype = rng.choice(["float64", "float32", "int64", "list"])
    fit_init = rng.random() < 0.2
    return {
        "n": n,
        "dim": dim,
        "n_components": n_components,
        "init": init,
        "n_init": n_init,
        "fn": fn,
        "metric_mds": metric_mds,
        "metric": metric,
        "dtype": dtype,
        "fit_init": fit_init,
    }


def applies(p):
    return p["init"] == "classical_mds" and p["n_components"] != 2 and not p["fit_init"]


def workaround(p):
    import numpy as np
    from sklearn.manifold import ClassicalMDS, MDS
    from sklearn.metrics import pairwise_distances

    pts = [[math.sin(1.7 * (i + 1) * (j + 1)) + 0.3 * j + 0.1 * i for j in range(p["dim"])] for i in range(p["n"])]
    dt_name = p["dtype"]
    if p["metric"] == "precomputed":
        D = pairwise_distances(np.asarray(pts, dtype=np.float64))
        X = D.astype(np.float32) if dt_name == "float32" else D
        D_for_init = X
    else:
        if dt_name == "float32":
            X = np.asarray(pts, dtype=np.float32)
        elif dt_name == "int64":
            X = np.round(np.asarray(pts, dtype=np.float64) * 20.0).astype(np.int64)
        elif dt_name == "list":
            X = pts
        else:
            X = np.asarray(pts, dtype=np.float64)
        D_for_init = pairwise_distances(np.asarray(X, dtype=np.float64), metric=p["metric"])

    if p["fit_init"]:
        init_arr = np.asarray(
            [[math.cos(0.5 * i + 0.7 * c) for c in range(p["n_components"])] for i in range(p["n"])],
            dtype=np.float64,
        )
    else:
        init_arr = ClassicalMDS(n_components=p["n_components"], metric="precomputed").fit_transform(D_for_init)

    model = MDS(
        n_components=p["n_components"],
        init="classical_mds",
        n_init=1,
        metric_mds=p["metric_mds"],
        metric=p["metric"],
        random_state=0,
    )
    if p["fn"] == "fit":
        model.fit(X, init=init_arr)
        emb = model.embedding_
    else:
        emb = model.fit_transform(X, init=init_arr)
    return [int(emb.shape[0]), int(emb.shape[1])]
