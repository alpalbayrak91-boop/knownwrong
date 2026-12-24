"""KernelPCA retains float32 rounding-noise eigencomponents when filtering zero eigenvalues."""
import math


def _make_points(n, d, scale=1.0, shift=0.3):
    pts = []
    half = max(1, n // 2)
    for i in range(n):
        c = -0.5 if i < half else 0.5
        j = i % half
        pts.append([
            shift + scale * (c + 0.15 * math.sin((k + 1.0) * (j + 1.0) + 0.3 * k))
            for k in range(d)
        ])
    return pts


def cases():
    X24 = _make_points(24, 3, scale=1.2, shift=0.4)
    X18 = _make_points(18, 2, scale=1.0, shift=-0.3)
    return [
        ("float32, linear, n_components=None, fit_transform", True,
         {"X": X24, "dtype": "float32", "kernel": "linear", "n_components": None,
          "remove_zero_eig": False, "solver": "auto", "copy": True, "fn": "fit_transform"}),
        ("float32, precomputed Gram, transform", True,
         {"X": X18, "dtype": "float32", "kernel": "precomputed", "n_components": None,
          "remove_zero_eig": False, "solver": "dense", "copy": True, "fn": "transform"}),
        ("float32, linear, n_components=8 > rank with remove_zero_eig=True, fit", True,
         {"X": X24, "dtype": "float32", "kernel": "linear", "n_components": 8,
          "remove_zero_eig": True, "solver": "arpack", "copy": False, "fn": "fit"}),
        ("float64, linear, n_components=None", False,
         {"X": X24, "dtype": "float64", "kernel": "linear", "n_components": None,
          "remove_zero_eig": False, "solver": "auto", "copy": True, "fn": "fit_transform"}),
        ("float32, explicit n_components <= rank", False,
         {"X": X24, "dtype": "float32", "kernel": "linear", "n_components": 2,
          "remove_zero_eig": True, "solver": "auto", "copy": True, "fn": "fit_transform"}),
        ("float32, n_components > rank with remove_zero_eig=False", False,
         {"X": X18, "dtype": "float32", "kernel": "linear", "n_components": 6,
          "remove_zero_eig": False, "solver": "dense", "copy": True, "fn": "fit_transform"}),
    ]


def _centered_rank(rows):
    n = len(rows)
    d = len(rows[0])
    means = [sum(r[j] for r in rows) / n for j in range(d)]
    a = [[r[j] - means[j] for j in range(d)] for r in rows]
    rank = 0
    for col in range(d):
        if rank >= n:
            break
        pivot = max(range(rank, n), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) <= 1e-7:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        for i in range(rank + 1, n):
            factor = a[i][col] / a[rank][col]
            for j in range(col, d):
                a[i][j] -= factor * a[rank][j]
        rank += 1
    return rank


def observed(p):
    import numpy as np
    from sklearn.decomposition import KernelPCA

    X = np.array(p["X"], dtype=p["dtype"])
    if p["kernel"] == "precomputed":
        X = X @ X.T
    model = KernelPCA(
        n_components=p["n_components"],
        kernel=p["kernel"],
        eigen_solver=p["solver"],
        remove_zero_eig=p["remove_zero_eig"],
        copy_X=p["copy"],
        random_state=0,
    )
    fn = p.get("fn", "fit_transform")
    if fn == "fit_transform":
        return int(model.fit_transform(X).shape[1])
    model.fit(X)
    if fn == "transform":
        return int(model.transform(X[:2]).shape[1])
    lam = model.eigenvalues_ if hasattr(model, "eigenvalues_") else model.lambdas_
    return int(len(lam))


def expected(p):
    r = _centered_rank(p["X"])
    k = p["n_components"]
    if k is None:
        return r
    if p["remove_zero_eig"]:
        return min(k, r)
    return min(k, len(p["X"]))
