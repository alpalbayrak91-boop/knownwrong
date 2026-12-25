"""Zero-eigenvalue directions of Covariance.from_eigendecomposition get scale 1 instead of 0."""
import math


def cases():
    identity = [[1.0, 0.0], [0.0, 1.0]]
    rotation = [[0.6, -0.8], [0.8, 0.6]]  # orthonormal columns
    return [
        ("mvn.rvs: eigendecomposition, all eigenvalues zero", True,
         {"func": "mvn_rvs", "mean": [1.0, -2.0], "eigvals": [0.0, 0.0],
          "eigvecs": identity, "direct": False, "seed": 0}),
        ("mvn.rvs: eigendecomposition, rotated null direction", True,
         {"func": "mvn_rvs", "mean": [2.0, 1.0], "eigvals": [0.0, 3.0],
          "eigvecs": rotation, "direct": False, "seed": 2}),
        ("Covariance.colorize: one zero eigenvalue, nonzero input there", True,
         {"func": "colorize", "x": [1.5, -2.0], "eigvals": [4.0, 0.0],
          "eigvecs": rotation, "direct": False}),
        ("1D Covariance.colorize: zero eigenvalue", True,
         {"func": "colorize", "x": [2.0], "eigvals": [0.0],
          "eigvecs": [[1.0]], "direct": False}),
        ("near miss: Covariance.colorize, input is zero at zero-eigenvalue index", False,
         {"func": "colorize", "x": [1.5, 0.0], "eigvals": [4.0, 0.0],
          "eigvecs": rotation, "direct": False}),
        ("near miss: mvn.rvs, every eigenvalue is positive", False,
         {"func": "mvn_rvs", "mean": [1.0, -2.0], "eigvals": [1.0, 2.0],
          "eigvecs": identity, "direct": False, "seed": 0}),
        ("near miss: mvn.rvs, singular matrix passed directly", False,
         {"func": "mvn_rvs", "mean": [2.0, 1.0], "eigvals": [0.0, 3.0],
          "eigvecs": rotation, "direct": True, "seed": 2}),
        ("near miss: Covariance.colorize, every eigenvalue is positive", False,
         {"func": "colorize", "x": [1.5, -2.0], "eigvals": [4.0, 1.0],
          "eigvecs": rotation, "direct": False}),
    ]


def observed(p):
    import numpy as np
    from scipy.stats import Covariance, multivariate_normal

    values = np.asarray(p["eigvals"], dtype=float)
    vectors = np.asarray(p["eigvecs"], dtype=float)
    d = len(values)
    if p["func"] == "colorize":
        cov = Covariance.from_eigendecomposition((values, vectors))
        res = cov.colorize(np.asarray(p["x"], dtype=float))
        return [float(v) for v in np.asarray(res, dtype=float).ravel()]

    mean = np.asarray(p["mean"], dtype=float)
    if p.get("direct", False):
        matrix = (vectors * values) @ vectors.T
        dist = multivariate_normal(mean=mean, cov=matrix, allow_singular=True)
    else:
        cov = Covariance.from_eigendecomposition((values, vectors))
        dist = multivariate_normal(mean=mean, cov=cov)

    samples = np.asarray(dist.rvs(size=8, random_state=p["seed"]), dtype=float).reshape(8, d)
    average = samples.mean(axis=0)
    support_part = ((average @ vectors) * (values > 0)) @ vectors.T
    null_part = average - support_part
    return [float(x) for x in null_part]


def expected(p):
    values = p["eigvals"]
    vectors = p["eigvecs"]
    n = len(values)
    if p["func"] == "colorize":
        # colorize(x) = x @ (V * sqrt(w)).T for 1D or 2D batch x
        x = p["x"]
        rows = x if (x and isinstance(x[0], list)) else [x]
        out = []
        for row in rows:
            for i in range(n):
                out.append(float(sum(row[j] * vectors[i][j] * math.sqrt(values[j]) for j in range(n))))
        return out

    # Nullspace projection of any valid draw equals (I - P) mean.
    mean = p["mean"]
    coefficients = [sum(mean[i] * vectors[i][j] for i in range(n)) for j in range(n)]
    support = [
        sum((coefficients[j] if values[j] > 0 else 0.0) * vectors[i][j] for j in range(n))
        for i in range(n)
    ]
    return [float(mean[i] - support[i]) for i in range(n)]


def same(a, b):
    # Allow floating-point roundoff in orthonormal projections and matrix multiplies.
    return len(a) == len(b) and all(
        abs(got - want) <= 1e-8 + 1e-8 * abs(want)
        for got, want in zip(a, b)
    )
