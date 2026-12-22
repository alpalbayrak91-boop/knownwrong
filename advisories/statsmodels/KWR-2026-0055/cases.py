"""UECM.from_ardl residuals mix level endog with fitted values in differences."""
import math
from fractions import Fraction


def cases():
    y = [10.0, 10.8, 10.3, 11.4, 10.6, 11.1, 12.0, 11.2, 10.5, 11.7,
         12.4, 11.0, 10.9, 12.2, 11.5, 12.8, 12.1, 13.0, 11.8, 12.6]
    x = [5.0, 4.6, 5.7, 5.2, 6.1, 5.4, 4.9, 6.3, 5.8, 6.7,
         5.1, 5.9, 6.4, 5.5, 6.8, 6.0, 7.1, 6.2, 5.6, 6.9]
    return [
        ("UECM resid from ARDL(1,1)", True,
         {"y": y, "x": x, "lags": 1, "xlags": 1, "uecm": True}),
        ("UECM resid from ARDL(2,1)", True,
         {"y": y, "x": x, "lags": 2, "xlags": 1, "uecm": True}),
        ("UECM resid from ARDL(1,2)", True,
         {"y": y, "x": x, "lags": 1, "xlags": 2, "uecm": True}),
        ("Direct ARDL(1,1) resid, outside from_ardl", False,
         {"y": y, "x": x, "lags": 1, "xlags": 1, "uecm": False}),
        ("Direct ARDL(2,1) resid, outside from_ardl", False,
         {"y": y, "x": x, "lags": 2, "xlags": 1, "uecm": False}),
        ("Direct ARDL(1,2) resid, outside from_ardl", False,
         {"y": y, "x": x, "lags": 1, "xlags": 2, "uecm": False}),
    ]


def observed(p):
    import numpy as np
    from statsmodels.tsa.ardl import ARDL, UECM

    # Two-dimensional inputs are the shapes used in the report and avoid
    # unrelated one-dimensional exog shape handling differences.
    y = np.asarray(p["y"], dtype=float).reshape(-1, 1)
    x = np.asarray(p["x"], dtype=float).reshape(-1, 1)
    ardl = ARDL(y, p["lags"], x, p["xlags"])
    fit = UECM.from_ardl(ardl).fit() if p["uecm"] else ardl.fit()
    return np.asarray(fit.resid, dtype=float).reshape(-1).tolist()


def expected(p):
    # The documented rule is: "The UECM should have the same residuals as the
    # equivalent ARDL, since no transformation is made to the residuals in
    # deriving the UECM from the ARDL." Compute those residuals directly by
    # OLS for the default ARDL(p,q), with an intercept and x lags 0 through q.
    y = [Fraction(v) for v in p["y"]]
    x = [Fraction(v) for v in p["x"]]
    py, px = p["lags"], p["xlags"]
    rows, target = [], []
    for t in range(max(py, px), len(y)):
        row = [Fraction(1)]
        row += [y[t - i] for i in range(1, py + 1)]
        row += [x[t - j] for j in range(px + 1)]
        rows.append(row)
        target.append(y[t])

    # Exact rational normal equations avoid numerical error in the reference.
    k = len(rows[0])
    a = [[sum(r[i] * r[j] for r in rows) for j in range(k)]
         for i in range(k)]
    b = [sum(r[i] * t for r, t in zip(rows, target)) for i in range(k)]
    for i in range(k):
        pivot = max(range(i, k), key=lambda r: abs(a[r][i]))
        a[i], a[pivot] = a[pivot], a[i]
        b[i], b[pivot] = b[pivot], b[i]
        for r in range(i + 1, k):
            factor = a[r][i] / a[i][i]
            for c in range(i, k):
                a[r][c] -= factor * a[i][c]
            b[r] -= factor * b[i]
    beta = [Fraction(0)] * k
    for i in range(k - 1, -1, -1):
        beta[i] = (b[i] - sum(a[i][j] * beta[j]
                              for j in range(i + 1, k))) / a[i][i]
    residuals = [t - sum(r[i] * beta[i] for i in range(k))
                 for r, t in zip(rows, target)]
    return [float(r) for r in residuals]


def same(a, b):
    # Allow only tiny OLS roundoff; the affected UECM values differ by levels.
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9)
