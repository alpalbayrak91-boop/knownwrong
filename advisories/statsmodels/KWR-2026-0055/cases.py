"""UECM.fit().resid mixes level endog with fitted values in differences."""
import math
from fractions import Fraction


def cases():
    y = [10.0, 10.8, 10.3, 11.4, 10.6, 11.1, 12.0, 11.2, 10.5, 11.7,
         12.4, 11.0, 10.9, 12.2, 11.5, 12.8, 12.1, 13.0, 11.8, 12.6]
    x = [5.0, 4.6, 5.7, 5.2, 6.1, 5.4, 4.9, 6.3, 5.8, 6.7,
         5.1, 5.9, 6.4, 5.5, 6.8, 6.0, 7.1, 6.2, 5.6, 6.9]
    return [
        ("UECM.from_ardl resid from ARDL(1,1)", True,
         {"y": y, "x": x, "lags": 1, "xlags": 1, "mode": "from_ardl", "trend": "c"}),
        ("UECM.from_ardl resid from ARDL(2,1)", True,
         {"y": y, "x": x, "lags": 2, "xlags": 1, "mode": "from_ardl", "trend": "c"}),
        ("Direct UECM(1,1) resid", True,
         {"y": y, "x": x, "lags": 1, "xlags": 1, "mode": "direct_uecm", "trend": "c"}),
        ("Direct UECM(2,2) trend=ct resid", True,
         {"y": y, "x": x, "lags": 2, "xlags": 2, "mode": "direct_uecm", "trend": "ct"}),
        ("Direct UECM(1,1) trend=n resid", True,
         {"y": y, "x": x, "lags": 1, "xlags": 1, "mode": "direct_uecm", "trend": "n"}),
        ("Direct ARDL(1,1) resid, outside UECM", False,
         {"y": y, "x": x, "lags": 1, "xlags": 1, "mode": "ardl", "trend": "c"}),
        ("Direct ARDL(2,1) resid, outside UECM", False,
         {"y": y, "x": x, "lags": 2, "xlags": 1, "mode": "ardl", "trend": "ct"}),
        ("Direct ARDL(1,2) trend=n resid, outside UECM", False,
         {"y": y, "x": x, "lags": 1, "xlags": 2, "mode": "ardl", "trend": "n"}),
    ]


def observed(p):
    import numpy as np
    from statsmodels.tsa.ardl import ARDL, UECM

    y = np.asarray(p["y"], dtype=float).reshape(-1, 1)
    x = np.asarray(p["x"], dtype=float).reshape(-1, 1)
    mode = p["mode"]
    trend = p.get("trend", "c")
    if mode == "ardl":
        fit = ARDL(y, p["lags"], x, p["xlags"], trend=trend).fit()
    elif mode == "from_ardl":
        ardl = ARDL(y, p["lags"], x, p["xlags"], trend=trend)
        fit = UECM.from_ardl(ardl).fit()
    elif mode == "direct_uecm":
        fit = UECM(y, p["lags"], x, p["xlags"], trend=trend).fit()
    else:
        raise ValueError(mode)
    return np.asarray(fit.resid, dtype=float).reshape(-1).tolist()


def expected(p):
    # UECM has the exact same residuals as the equivalent ARDL(p, q).
    # Compute OLS residuals of ARDL(p, q) in exact rational arithmetic.
    y = [Fraction(v) for v in p["y"]]
    x = [Fraction(v) for v in p["x"]]
    py, px = p["lags"], p["xlags"]
    trend = p.get("trend", "c")
    start = max(py, px)
    if all(v == 0 for v in y[start - 1:]):
        return [0.0] * (len(y) - start)
    rows, target = [], []
    for t in range(start, len(y)):
        row = []
        if "c" in trend:
            row.append(Fraction(1))
        if "t" in trend:
            row.append(Fraction(t + 1))
        row += [y[t - i] for i in range(1, py + 1)]
        row += [x[t - j] for j in range(px + 1)]
        rows.append(row)
        target.append(y[t])

    k = len(rows[0])
    a = [[sum(r[i] * r[j] for r in rows) for j in range(k)]
         for i in range(k)]
    b = [sum(r[i] * t for r, t in zip(rows, target)) for i in range(k)]
    for i in range(k):
        pivot = max(range(i, k), key=lambda r: abs(a[r][i]))
        a[i], a[pivot] = a[pivot], a[i]
        b[i], b[pivot] = b[pivot], b[i]
        if a[i][i] == 0:
            continue
        for r in range(i + 1, k):
            factor = a[r][i] / a[i][i]
            for c in range(i, k):
                a[r][c] -= factor * a[i][c]
            b[r] -= factor * b[i]
    beta = [Fraction(0)] * k
    for i in range(k - 1, -1, -1):
        if a[i][i] == 0:
            beta[i] = Fraction(0)
        else:
            beta[i] = (b[i] - sum(a[i][j] * beta[j]
                                  for j in range(i + 1, k))) / a[i][i]
    residuals = [t - sum(r[i] * beta[i] for i in range(k))
                 for r, t in zip(rows, target)]
    return [float(r) for r in residuals]


def same(a, b):
    # Allow only tiny OLS roundoff; tighter abs_tol catches small-scale y_{t-1} shifts.
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-12)
