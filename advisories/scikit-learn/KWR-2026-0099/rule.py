import math
import random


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


def sample(rng: random.Random):
    d = rng.randint(1, 4)
    # Cover rank-deficient sample counts below old r+10 threshold (e.g. d=4 -> n=12,13) and larger sizes
    n = rng.randint(max(12, d + 6), d + 26)
    dtype = rng.choice(["float32", "float32", "float64"])
    kernel = rng.choice(["linear", "precomputed"])
    copy = rng.choice([True, False])
    fn = rng.choice(["fit", "fit_transform", "transform"])

    scale = rng.uniform(0.8, 2.5)
    shift = rng.uniform(-0.15, 0.15) * scale
    X = []
    for i in range(n):
        c = -0.5 if i < n // 2 else 0.5
        X.append([
            shift + scale * (c + 0.25 * math.sin((k + 1.3) * (i + 1.0)) + rng.uniform(-0.15, 0.15))
            for k in range(d)
        ])

    r = _centered_rank(X)
    if dtype == "float32":
        mode = rng.choice(["none", "none", "gt_rem", "le_rank", "gt_norem"])
    else:
        mode = rng.choice(["none", "gt_rem", "le_rank", "gt_norem"])

    if mode == "none":
        n_comp = None
        rem = rng.choice([False, True])
        solver = rng.choice(["auto", "dense"])
    elif mode == "gt_rem":
        n_comp = rng.randint(r + 1, n - 1)
        rem = True
        solver = rng.choice(["auto", "dense", "arpack"]) if 2 * n_comp + 1 <= n else rng.choice(["auto", "dense"])
    elif mode == "gt_norem":
        n_comp = rng.randint(r + 1, n - 1)
        rem = False
        solver = rng.choice(["auto", "dense"])
    else:
        n_comp = rng.randint(1, r)
        rem = rng.choice([False, True])
        solver = rng.choice(["auto", "dense", "arpack"])

    return {
        "X": X,
        "dtype": dtype,
        "kernel": kernel,
        "n_components": n_comp,
        "remove_zero_eig": rem,
        "solver": solver,
        "copy": copy,
        "fn": fn,
    }


def applies(p):
    if p["dtype"] != "float32":
        return False
    r = _centered_rank(p["X"])
    if len(p["X"]) <= r:
        return False
    k = p["n_components"]
    return k is None or (p["remove_zero_eig"] and k > r)


def workaround(p):
    import numpy as np
    from sklearn.decomposition import KernelPCA

    X = np.array(p["X"], dtype=p["dtype"]).astype(np.float64)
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
