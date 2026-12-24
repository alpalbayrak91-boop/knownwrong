import random


def sample(rng: random.Random):
    method = rng.choice(["wald_test", "t_test", "f_test"])
    design = rng.choice(["full", "full", "full", "intercept"])
    if design == "intercept":
        k = 1
        n_groups = rng.choice([2, 3])
        m = rng.choice([1, 2, 3])
    else:
        n_groups = rng.choice([2, 3])
        k = n_groups
        m = rng.choice([1, 2, 2, 3])
    # Distinct-ish counts so swapped C/F coefficients are not accidentally equal.
    counts = [[rng.randint(12, 85) for _ in range(m + 1)] for _ in range(n_groups)]
    dim = k * m
    container = rng.choice(["numpy", "pandas", "formula"] if design == "full" else ["numpy", "pandas"])
    use_f = rng.choice([False, True]) if method == "wald_test" else (method == "f_test")
    use_t = rng.choice([False, True]) if method == "t_test" else False

    kind = rng.choice(["onehot", "onehot", "diff", "sym", "multi"])
    if method == "t_test" and kind == "multi":
        kind = "diff"
    if dim == 1:
        rows = [[1]]
    elif kind == "onehot":
        idx = rng.randrange(dim)
        r = [0] * dim
        r[idx] = 1
        rows = [r]
    elif kind == "diff":
        i, j = rng.sample(range(dim), 2)
        r = [0] * dim
        r[i] = 1
        r[j] = rng.choice([-1, 1])
        rows = [r]
    elif kind == "sym":
        rows = [[1] * dim]
    else:
        i, j = rng.sample(range(dim), 2)
        r1 = [0] * dim
        r1[i] = 1
        r2 = [0] * dim
        r2[j] = 1
        rows = [r1, r2]
    return {
        "method": method,
        "design": design,
        "container": container,
        "counts": counts,
        "rows": rows,
        "use_f": use_f,
        "use_t": use_t,
    }


def applies(p):
    if p["design"] == "intercept":
        return False
    k = len(p["counts"])
    m = len(p["counts"][0]) - 1
    if k < 2 or m < 2:
        return False
    # Map F-order flat index j = e*k + g to C-order flat index g*m + e.
    perm = [(j % k) * m + (j // k) for j in range(k * m)]
    return any(row[j] != row[perm[j]] for row in p["rows"] for j in range(k * m))


def workaround(p):
    import numpy as np
    import statsmodels.api as sm

    counts = p["counts"]
    design = p["design"]
    y, x = [], []
    for g, cell in enumerate(counts):
        xrow = [1.0] + [float(g == h) for h in range(1, len(counts))] if design == "full" else [1.0]
        for outcome, n in enumerate(cell):
            y.extend([outcome] * n)
            x.extend([xrow] * n)
    res = sm.MNLogit(np.asarray(y, dtype=float), np.asarray(x, dtype=float)).fit(
        method="newton", maxiter=100, tol=1e-12, disp=0
    )
    beta = np.asarray(res.params, dtype=float).ravel(order="F")
    cov = np.asarray(res.cov_params(), dtype=float)
    R = np.asarray(p["rows"], dtype=float)
    Rb = R @ beta
    RVR = R @ cov @ R.T
    if p["method"] == "t_test":
        return float(Rb[0] / np.sqrt(RVR[0, 0]))
    stat = float(Rb @ np.linalg.solve(RVR, Rb))
    if p["method"] == "f_test" or p.get("use_f"):
        stat /= float(R.shape[0])
    return stat
