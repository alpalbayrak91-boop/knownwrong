import math
import random


def _orthonormal(rng: random.Random, dim: int):
    if dim == 1:
        return [[rng.choice([-1.0, 1.0])]]
    if dim == 2:
        theta = rng.uniform(0.0, 2.0 * math.pi)
        c, s = math.cos(theta), math.sin(theta)
        return [[c, -s], [s, c]]
    # 3D Householder reflection from a random unit vector
    u = [rng.uniform(-1.0, 1.0) for _ in range(3)]
    norm = math.sqrt(sum(v * v for v in u))
    if norm < 1e-6:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    u = [v / norm for v in u]
    return [[(1.0 if i == j else 0.0) - 2.0 * u[i] * u[j] for j in range(3)] for i in range(3)]


def sample(rng: random.Random):
    dim = rng.choice([1, 2, 3])
    eigvecs = (
        [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        if rng.random() < 0.35 else _orthonormal(rng, dim)
    )
    has_zero = rng.random() < 0.6
    eigvals = [round(rng.uniform(0.2, 5.0), 3) for _ in range(dim)]
    if has_zero:
        n_zeros = rng.randint(1, dim)
        for idx in rng.sample(range(dim), n_zeros):
            eigvals[idx] = 0.0
    elif rng.random() < 0.25:
        eigvals[rng.randrange(dim)] = rng.choice([1e-16, 1e-12])

    func = rng.choice(["mvn_rvs", "colorize"])
    if func == "colorize":
        batch = rng.random() < 0.25
        n_rows = rng.randint(2, 4) if batch else 1
        rows = []
        zero_null = has_zero and rng.random() < 0.25
        for _ in range(n_rows):
            row = [rng.choice([-1.0, 1.0]) * round(rng.uniform(0.4, 4.0), 3) for _ in range(dim)]
            if zero_null:
                for j, w in enumerate(eigvals):
                    if w == 0.0:
                        row[j] = 0.0
            rows.append(row)
        x = rows if batch else rows[0]
        return {"func": "colorize", "x": x, "eigvals": eigvals, "eigvecs": eigvecs,
                "direct": rng.choice([False, True])}

    mean = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(dim)]
    direct = rng.random() < 0.35
    return {"func": "mvn_rvs", "mean": mean, "eigvals": eigvals, "eigvecs": eigvecs,
            "direct": direct, "seed": rng.randint(0, 20000)}


def applies(p):
    zero_idx = [j for j, w in enumerate(p["eigvals"]) if w == 0.0]
    if not zero_idx:
        return False
    if p["func"] == "colorize":
        x = p["x"]
        rows = x if (x and isinstance(x[0], list)) else [x]
        return any(row[j] != 0.0 for row in rows for j in zero_idx)
    return not p.get("direct", False)


def workaround(p):
    import numpy as np
    from scipy.stats import multivariate_normal

    values = np.asarray(p["eigvals"], dtype=float)
    vectors = np.asarray(p["eigvecs"], dtype=float)
    d = len(values)
    if p["func"] == "colorize":
        x = np.asarray(p["x"], dtype=float)
        res = x @ (vectors * np.sqrt(values)).T
        return [float(v) for v in np.asarray(res, dtype=float).ravel()]

    mean = np.asarray(p["mean"], dtype=float)
    matrix = (vectors * values) @ vectors.T
    dist = multivariate_normal(mean=mean, cov=matrix, allow_singular=True)
    samples = np.asarray(dist.rvs(size=8, random_state=p["seed"]), dtype=float).reshape(8, d)
    average = samples.mean(axis=0)
    support_part = ((average @ vectors) * (values > 0)) @ vectors.T
    null_part = average - support_part
    return [float(x) for x in null_part]
