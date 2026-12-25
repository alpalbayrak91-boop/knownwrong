"""KernelPCA on float32 data uses 1e-12 instead of 1e-7 when filtering zero eigenvalues."""
import math


def _sample_rows(n, d):
    rows = []
    for i in range(n):
        c = -0.5 if i < n // 2 else 0.5
        rows.append([c + 0.25 * math.sin((k + 1.3) * (i + 1.0)) for k in range(d)])
    return rows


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
        if abs(a[pivot][col]) <= 1e-6:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        for i in range(rank + 1, n):
            factor = a[i][col] / a[rank][col]
            for j in range(col, d):
                a[i][j] -= factor * a[rank][j]
        rank += 1
    return rank


def cases():
    X18 = _sample_rows(18, 3)
    X8 = _sample_rows(8, 2)
    return [
        ("float32 linear n_components=None fit_transform", True,
         {"X": X18, "dtype": "float32", "kernel": "linear", "n_components": None,
          "remove_zero_eig": False, "solver": "auto", "copy": True, "fn": "fit_transform"}),
        ("float32 precomputed remove_zero_eig=True n_components=6 (n < r + 10)", True,
         {"X": X8, "dtype": "float32", "kernel": "precomputed", "n_components": 6,
          "remove_zero_eig": True, "solver": "dense", "copy": True, "fn": "fit"}),
        ("float32 linear remove_zero_eig=True transform", True,
         {"X": X18, "dtype": "float32", "kernel": "linear", "n_components": 8,
          "remove_zero_eig": True, "solver": "arpack", "copy": False, "fn": "transform"}),
        ("float64 linear n_components=None", False,
         {"X": X18, "dtype": "float64", "kernel": "linear", "n_components": None,
          "remove_zero_eig": False, "solver": "auto", "copy": True, "fn": "fit_transform"}),
        ("float32 linear n_components=2 <= true rank", False,
         {"X": X18, "dtype": "float32", "kernel": "linear", "n_components": 2,
          "remove_zero_eig": True, "solver": "auto", "copy": True, "fn": "fit_transform"}),
        ("float32 linear n_components=6 with remove_zero_eig=False", False,
         {"X": X18, "dtype": "float32", "kernel": "linear", "n_components": 6,
          "remove_zero_eig": False, "solver": "dense", "copy": True, "fn": "fit_transform"}),
    ]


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
    fn = p["fn"]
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
        return int(r)
    if p["remove_zero_eig"]:
        return int(min(k, r))
    return int(min(k, len(p["X"])))
