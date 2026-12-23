"""BayesianRidge.sigma_ omits null-space covariance when p > n."""


def cases():
    return [
        ("p=3, n=2, full row rank", True, {
            "X": [[1, 0, 1], [0, 1, 1]],
            "y": [1, 2],
        }),
        ("p=4, n=2, two-dimensional null space", True, {
            "X": [[1, 1, 0, 0], [0, 0, 1, 1]],
            "y": [1, -1],
        }),
        ("p=4, n=3, full row rank", True, {
            "X": [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1]],
            "y": [1, 2, 3],
        }),
        ("near miss: square design, p=n=3", False, {
            "X": [[1, 0, 1], [0, 1, 1], [1, 1, -1]],
            "y": [1, 2, 1],
        }),
        ("near miss: tall design, p=2 and n=4", False, {
            "X": [[1, 0], [0, 1], [1, 1], [1, -1]],
            "y": [1, 2, 3, 0],
        }),
        ("near miss: square orthogonal design, p=n=4", False, {
            "X": [[1, 1, 1, 1], [1, -1, 1, -1],
                  [1, 1, -1, -1], [1, -1, -1, 1]],
            "y": [1, 2, 3, 4],
        }),
    ]


def observed(p):
    from sklearn.linear_model import BayesianRidge

    X, y = p["X"], p["y"]
    reg = BayesianRidge(fit_intercept=False).fit(X, y)
    d = len(X[0])
    sigma = reg.sigma_.tolist()
    lam = float(reg.lambda_)
    alpha = float(reg.alpha_)

    # Form the posterior precision using public fitted attributes.
    precision = [
        [
            (lam if i == j else 0.0)
            + alpha * sum(row[i] * row[j] for row in X)
            for j in range(d)
        ]
        for i in range(d)
    ]

    # A correct covariance satisfies sigma @ precision = I. Its trace is a
    # scalar check that avoids depending on the fitted hyperparameter values.
    return float(sum(
        sum(sigma[i][k] * precision[k][i] for k in range(d))
        for i in range(d)
    ))


def expected(p):
    # The documented rule is
    # sigma_ = (lambda_ * I + alpha_ * X.T @ X) ** -1.
    # Therefore sigma_ @ precision is the identity and its trace is exactly
    # n_features. With the reduced SVD and p > n, it is instead a rank-n
    # row-space projection, whose trace is only n.
    return float(len(p["X"][0]))
