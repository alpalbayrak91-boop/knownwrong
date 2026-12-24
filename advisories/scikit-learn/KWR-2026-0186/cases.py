"""Predictive std must be symmetric around the training feature center (or origin when fit_intercept=False)."""


def cases():
    x1 = [[98.0], [99.0], [100.0], [101.0], [102.0]]
    y1 = [197.0, 198.5, 202.0, 202.5, 205.0]
    x1_c = [[-2.0], [-1.0], [0.0], [1.0], [2.0]]
    y1_c = [-3.0, -1.5, 1.0, 3.5, 5.0]
    x2 = [[100.0, 50.0], [101.0, 52.0], [102.0, 49.0], [103.0, 51.0], [104.0, 48.0], [105.0, 50.0]]
    y2 = [10.0, 13.0, 11.5, 14.2, 12.1, 15.0]
    return [
        ("BayesianRidge 1D uncentered, symmetric offsets around mean", True, {
            "model": "bayes", "X": x1, "y": y1, "fit_intercept": True,
            "weights": None, "dtype": "float64", "delta": [25.0],
        }),
        ("ARDRegression 2D uncentered, symmetric offsets around mean", True, {
            "model": "ard", "X": x2, "y": y2, "fit_intercept": True,
            "weights": None, "dtype": "float64", "delta": [10.0, 5.0],
        }),
        ("BayesianRidge zero unweighted mean made nonzero by sample_weight", True, {
            "model": "bayes", "X": [[-2.0], [-1.0], [1.0], [2.0]], "y": [-3.0, -1.2, 1.4, 3.1],
            "fit_intercept": True, "weights": [1.0, 1.0, 5.0, 5.0], "dtype": "float32", "delta": [3.0],
        }),
        ("BayesianRidge centered training features", False, {
            "model": "bayes", "X": x1_c, "y": y1_c, "fit_intercept": True,
            "weights": None, "dtype": "float64", "delta": [2.0],
        }),
        ("ARDRegression centered training features", False, {
            "model": "ard", "X": x1_c, "y": y1_c, "fit_intercept": True,
            "weights": None, "dtype": "float32", "delta": [2.0],
        }),
        ("BayesianRidge uncentered training features without intercept", False, {
            "model": "bayes", "X": x1, "y": y1, "fit_intercept": False,
            "weights": None, "dtype": "float64", "delta": [25.0],
        }),
    ]


def _center(X, fi, weights):
    d = len(X[0])
    if not fi:
        return [0.0] * d
    n = len(X)
    if weights is not None:
        wsum = sum(weights)
        return [sum(X[i][j] * weights[i] for i in range(n)) / wsum for j in range(d)]
    return [sum(X[i][j] for i in range(n)) / n for j in range(d)]


def observed(p):
    import numpy as np
    from sklearn.linear_model import ARDRegression, BayesianRidge

    dt_name = p.get("dtype", "float64")
    dt = np.float32 if dt_name == "float32" else (np.int64 if dt_name == "int64" else np.float64)
    out_dt = np.float32 if dt_name == "float32" else np.float64

    Xa = np.asarray(p["X"], dtype=dt)
    ya = np.asarray(p["y"], dtype=out_dt)
    if p["model"] == "bayes":
        sw = None if p.get("weights") is None else np.asarray(p["weights"], dtype=out_dt)
        reg = BayesianRidge(fit_intercept=p["fit_intercept"]).fit(Xa, ya, sample_weight=sw)
    else:
        reg = ARDRegression(fit_intercept=p["fit_intercept"]).fit(Xa, ya)

    c = _center(p["X"], p["fit_intercept"], p.get("weights") if p["model"] == "bayes" else None)
    delta = p["delta"]
    x_test = np.asarray(
        [[c[j] + delta[j] for j in range(len(c))], [c[j] - delta[j] for j in range(len(c))]],
        dtype=out_dt,
    )
    _, std = reg.predict(x_test, return_std=True)
    return float(std[0]) - float(std[1])


def expected(p):
    # Predictive variance is 1/alpha + (x - c)^T Sigma (x - c) where c is the
    # (possibly weighted) training feature mean when fit_intercept=True and 0
    # when fit_intercept=False. Evaluating at c + delta and c - delta gives
    # identical quadratic forms (+delta)^T Sigma (+delta) == (-delta)^T Sigma (-delta).
    return 0.0


def same(a, b):
    return abs(a - b) <= 1e-4
