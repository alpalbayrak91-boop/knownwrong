"""nbinom.logcdf misplaces CDF<=0.5 entries after CDF>0.5 entries and forgets floor(x) for CDF>0.5."""
import math


def cases():
    return [
        ("issue example: CDF>0.5 at index 1 precedes CDF<=0.5 at index 2", True,
         {"x": [0, 5, 0, 5], "n": 4.8, "p": 0.45, "loc": 0}),
        ("increasing x with array p crossing 0.5 downward", True,
         {"x": [1, 2], "n": 4.8, "p": [0.9, 0.1], "loc": 0}),
        ("scalar x with array p crossing 0.5 downward", True,
         {"x": 2, "n": 4.8, "p": [0.9, 0.1], "loc": 0}),
        ("scalar non-integer x with CDF>0.5", True,
         {"x": 5.5, "n": 4.8, "p": 0.45, "loc": 0}),
        ("non-integer x with CDF>0.5", True,
         {"x": [5.5, 8.2], "n": 4.8, "p": 0.45, "loc": 0}),
        ("sorted issue example: all CDF<=0.5 precede CDF>0.5", False,
         {"x": [0, 0, 5, 5], "n": 4.8, "p": 0.45, "loc": 0}),
        ("non-integer x and float loc with integer x - loc", False,
         {"x": [5.5, 8.5], "n": 4.8, "p": 0.45, "loc": 0.5}),
        ("decreasing x where all entries have CDF<=0.5", False,
         {"x": [2, 1, 0], "n": 4.8, "p": 0.45, "loc": 0}),
        ("decreasing x where all entries have CDF>0.5", False,
         {"x": [25, 20, 15], "n": 4.8, "p": 0.45, "loc": 0}),
    ]


def observed(p):
    import numpy as np
    from scipy.stats import nbinom

    values = nbinom.logcdf(p["x"], p["n"], p["p"], loc=p.get("loc", 0))
    return [float(v) for v in np.asarray(values, dtype=float).ravel()]


def _to_grid(val):
    if not isinstance(val, list):
        return [[val]], (1, 1)
    if not val:
        return [[]], (1, 0)
    if isinstance(val[0], list):
        return val, (len(val), len(val[0]))
    return [val], (1, len(val))


def _broadcast_triples(p):
    gx, sx = _to_grid(p["x"])
    gn, sn = _to_grid(p["n"])
    gp, sp = _to_grid(p["p"])
    rows = max(sx[0], sn[0], sp[0])
    cols = max(sx[1], sn[1], sp[1])
    loc = p.get("loc", 0)
    out = []
    for r in range(rows):
        for c in range(cols):
            xv = gx[r if sx[0] > 1 else 0][c if sx[1] > 1 else 0]
            nv = gn[r if sn[0] > 1 else 0][c if sn[1] > 1 else 0]
            pv = gp[r if sp[0] > 1 else 0][c if sp[1] > 1 else 0]
            out.append((xv - loc, nv, pv))
    return out


def _nbinom_logcdf(x_shifted, n, prob):
    if x_shifted < 0:
        return float("-inf")
    k_max = math.floor(x_shifted)
    if prob >= 1.0:
        return 0.0
    mass = prob ** n
    cdf = mass
    for k in range(1, k_max + 1):
        mass *= (n + k - 1) * (1.0 - prob) / k
        cdf += mass
    if cdf <= 0.5:
        return float("-inf") if cdf <= 0.0 else math.log(cdf)
    sf = 0.0
    k = k_max + 1
    while True:
        mass *= (n + k - 1) * (1.0 - prob) / k
        sf += mass
        if mass <= sf * 1e-16 or k > k_max + 5000:
            break
        k += 1
    return math.log1p(-sf)


def expected(p):
    return [_nbinom_logcdf(x_s, n, prob) for x_s, n, prob in _broadcast_triples(p)]
