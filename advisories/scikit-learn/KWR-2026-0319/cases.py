"""SelectFromModel used the mean importance threshold for pure-L1 ElasticNet."""


def case_data(coefficients):
    # Orthogonal columns make the fitted coefficients easy to compute exactly.
    X = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
    y = []
    for coefficient in coefficients:
        y.extend([coefficient, -coefficient])
    return X, y


def make_payload(model, data, threshold=None, l1_ratio=None):
    return {
        "model": model,
        "X": data[0],
        "y": data[1],
        "threshold": threshold,
        "l1_ratio": l1_ratio,
    }


def cases():
    first = case_data([12.0, 4.0, 1.0])
    second = case_data([9.0, 6.0, 3.0])
    third = case_data([20.0, 2.0, 1.0])
    return [
        ("ElasticNet pure L1, unequal coefficients", True,
         make_payload("elastic_net", first, l1_ratio=1.0)),
        ("ElasticNet pure L1, another coefficient scale", True,
         make_payload("elastic_net", second, l1_ratio=1.0)),
        ("ElasticNet pure L1, one large coefficient", True,
         make_payload("elastic_net", third, l1_ratio=1.0)),
        ("ElasticNet mixed L1/L2 keeps the mean default", False,
         make_payload("elastic_net", first, l1_ratio=0.5)),
        ("LinearRegression default is mean importance", False,
         make_payload("linear_regression", second)),
        ("ElasticNet explicit numeric threshold is respected", False,
         make_payload("elastic_net", third, threshold=0.25, l1_ratio=1.0)),
    ]


def observed(p):
    from sklearn.feature_selection import SelectFromModel
    from sklearn.linear_model import ElasticNet, LinearRegression

    if p["model"] == "elastic_net":
        estimator = ElasticNet(
            fit_intercept=False,
            l1_ratio=p["l1_ratio"],
            max_iter=10000,
            tol=1e-12,
        )
    else:
        estimator = LinearRegression(fit_intercept=False)
    selector = SelectFromModel(estimator, threshold=p["threshold"])
    selector.fit(p["X"], p["y"])
    return float(selector.threshold_)


def expected(p):
    # SelectFromModel documents: "If None and if the estimator has a parameter
    # penalty set to l1, either explicitly or implicitly (e.g, Lasso), the value
    # 1e-5 is used. Otherwise, 'mean' is used by default." ElasticNet with
    # l1_ratio=1 has exactly an L1 penalty.
    if p["threshold"] is not None:
        return float(p["threshold"])
    if p["model"] == "elastic_net" and p["l1_ratio"] == 1.0:
        return 1e-5

    # Each OLS coefficient is c_j = dot(X_j, y) / dot(X_j, X_j), because the
    # columns are orthogonal.
    X, y = p["X"], p["y"]
    coefficients = []
    for column in range(len(X[0])):
        denominator = sum(row[column] ** 2 for row in X)
        numerator = sum(row[column] * value for row, value in zip(X, y))
        coefficients.append(numerator / denominator)

    if p["model"] == "linear_regression":
        importances = [abs(c) for c in coefficients]
    else:
        # For mixed ElasticNet with default alpha=1, coordinatewise stationarity
        # on this design gives |w_j| = max(|c_j|-3*r, 0) / (1+3*(1-r)),
        # where r is l1_ratio. The mean threshold is the mean of these values.
        ratio = p["l1_ratio"]
        importances = [
            max(0.0, abs(c) - 3.0 * ratio) / (1.0 + 3.0 * (1.0 - ratio))
            for c in coefficients
        ]
    return sum(importances) / len(importances)
