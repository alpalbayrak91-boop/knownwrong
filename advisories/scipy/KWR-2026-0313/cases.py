"""Zero-eigenvalue directions of an eigendecomposed Covariance incorrectly get random noise."""


def cases():
    identity = [[1.0, 0.0], [0.0, 1.0]]
    rotation = [[0.6, -0.8], [0.8, 0.6]]  # orthonormal columns
    return [
        ("eigendecomposition, all eigenvalues zero", True,
         {"mean": [1.0, -2.0], "eigvals": [0.0, 0.0],
          "eigvecs": identity, "direct": False, "seed": 0}),
        ("eigendecomposition, one zero eigenvalue", True,
         {"mean": [0.5, -1.0], "eigvals": [4.0, 0.0],
          "eigvecs": identity, "direct": False, "seed": 1}),
        ("eigendecomposition, rotated null direction", True,
         {"mean": [2.0, 1.0], "eigvals": [0.0, 3.0],
          "eigvecs": rotation, "direct": False, "seed": 2}),
        ("near miss: every eigenvalue is positive", False,
         {"mean": [1.0, -2.0], "eigvals": [1.0, 2.0],
          "eigvecs": identity, "direct": False, "seed": 0}),
        ("near miss: the same zero matrix passed directly", False,
         {"mean": [1.0, -2.0], "eigvals": [0.0, 0.0],
          "eigvecs": identity, "direct": True, "seed": 0}),
        ("near miss: the same rotated singular matrix passed directly", False,
         {"mean": [2.0, 1.0], "eigvals": [0.0, 3.0],
          "eigvecs": rotation, "direct": True, "seed": 2}),
    ]


def observed(p):
    import numpy as np
    from scipy.stats import Covariance, multivariate_normal

    mean = np.asarray(p["mean"], dtype=float)
    values = np.asarray(p["eigvals"], dtype=float)
    vectors = np.asarray(p["eigvecs"], dtype=float)
    if p["direct"]:
        matrix = (vectors * values) @ vectors.T
        dist = multivariate_normal(mean=mean, cov=matrix, allow_singular=True)
    else:
        cov = Covariance.from_eigendecomposition((values, vectors))
        dist = multivariate_normal(mean=mean, cov=cov)

    # Fixed seeds make this reproducible. A correct sample has a deterministic
    # projection onto the nullspace, so averaging draws changes only its support.
    samples = np.asarray(dist.rvs(size=8, random_state=p["seed"]), dtype=float)
    average = samples.mean(axis=0)
    support_part = ((average @ vectors) * (values > 0)) @ vectors.T
    null_part = average - support_part
    return [float(x) for x in null_part]


def expected(p):
    # For C = V diag(w) V.T, a normal draw is
    # x = mean + V diag(sqrt(w)) z. Thus zero-eigenvalue directions contribute
    # no noise: if P projects onto the positive-eigenvalue support, the required
    # nullspace projection is (I-P)x = (I-P)mean. Compute that projection using
    # the orthonormal eigenvector columns supplied in each case.
    mean = p["mean"]
    values = p["eigvals"]
    vectors = p["eigvecs"]
    n = len(mean)
    coefficients = [
        sum(mean[i] * vectors[i][j] for i in range(n))
        for j in range(n)
    ]
    support = [
        sum(
            (coefficients[j] if values[j] > 0 else 0.0) * vectors[i][j]
            for j in range(n)
        )
        for i in range(n)
    ]
    return [float(mean[i] - support[i]) for i in range(n)]


def same(a, b):
    # Allow only floating-point roundoff in the orthonormal projections.
    return len(a) == len(b) and all(
        abs(got - want) <= 1e-8 + 1e-8 * abs(want)
        for got, want in zip(a, b)
    )
