"""LinearRegression on float32 with many rows truncates singular values because cond = eps32 * n_samples."""
import math


def cases():
    # Each case builds a deterministic, nearly collinear 2-column design matrix.
    # n is the number of rows; the columns are x1 and x2 = 0.3*x1 + 0.1*noise, so the
    # singular value ratio is about 0.058, while cond = eps32 * n grows with n.
    return [
        ("float32, 600k rows, collinear", True, {"n": 600000, "dtype": "float32", "fit_intercept": False, "positive": False}),
        ("float32, 1M rows, collinear", True, {"n": 1000000, "dtype": "float32", "fit_intercept": False, "positive": False}),
        ("float32, 2M rows, collinear", True, {"n": 2000000, "dtype": "float32", "fit_intercept": False, "positive": False}),
        ("float64, 600k rows, collinear", False, {"n": 600000, "dtype": "float64", "fit_intercept": False, "positive": False}),
        ("float32, 2000 rows, collinear", False, {"n": 2000, "dtype": "float32", "fit_intercept": False, "positive": False}),
        ("float32, 600k rows, well conditioned", False, {"n": 600000, "dtype": "float32", "fit_intercept": False, "positive": False, "well_conditioned": True}),
        ("float32, 600k rows, positive=True uses NNLS", False, {"n": 600000, "dtype": "float32", "fit_intercept": False, "positive": True}),
    ]


def _data(p):
    """Deterministic data: x1 = (i * 0.6180339887) mod 1, x2 = 0.3*x1 + 0.1*noise."""
    n = p["n"]
    well = p.get("well_conditioned", False)
    x1 = [((i * 0.6180339887498949) % 1.0) for i in range(n)]
    if well:
        x2 = [((i * 0.7548776662466927) % 1.0) for i in range(n)]
    else:
        x2 = [0.3 * x1[i] + 0.1 * (((i * 0.4142135623730951) % 1.0)) for i in range(n)]
    y = [0.5 * x1[i] + 2.0 * x2[i] + 0.1 * (((i * 0.7320508075688772) % 1.0)) for i in range(n)]
    return x1, x2, y


def observed(p):
    import numpy as np
    from sklearn.linear_model import LinearRegression

    x1, x2, y = _data(p)
    dt = np.float32 if p["dtype"] == "float32" else np.float64
    X = np.column_stack([np.array(x1, dtype=dt), np.array(x2, dtype=dt)])
    yv = np.array(y, dtype=dt)
    model = LinearRegression(
        fit_intercept=p["fit_intercept"], positive=p["positive"]
    ).fit(X, yv)
    return [float(c) for c in model.coef_]


def expected(p):
    # The correct value is the ordinary least-squares solution: the coefficients that
    # minimize ||y - X b||^2 (LinearRegression's documented objective). We compute it
    # exactly from the normal equations in float64 using only the standard library.
    # For positive=True the documented objective is the non-negative least-squares
    # problem; the unconstrained solution here has both coefficients positive, so it
    # is also the NNLS solution.
    x1, x2, y = _data(p)
    n = len(y)
    if p["fit_intercept"]:
        m1 = sum(x1) / n
        m2 = sum(x2) / n
        my = sum(y) / n
        x1 = [v - m1 for v in x1]
        x2 = [v - m2 for v in x2]
        y = [v - my for v in y]
    s11 = sum(a * a for a in x1)
    s12 = sum(a * b for a, b in zip(x1, x2))
    s22 = sum(b * b for b in x2)
    s1y = sum(a * c for a, c in zip(x1, y))
    s2y = sum(b * c for b, c in zip(x2, y))
    det = s11 * s22 - s12 * s12
    b1 = (s22 * s1y - s12 * s2y) / det
    b2 = (s11 * s2y - s12 * s1y) / det
    return [b1, b2]


def same(a, b):
    # Coefficients are O(1); allow a small relative tolerance for float32 rounding.
    return all(abs(x - y) <= 1e-3 * max(1.0, abs(y)) for x, y in zip(a, b))
