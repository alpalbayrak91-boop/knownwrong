"""nbinom.logcdf misplaces CDF<=0.5 entries after CDF>0.5 entries and forgets floor(x) for CDF>0.5."""
import math


def cases():
    return [
        ("issue example: CDF>0.5 at index 1 precedes CDF<=0.5 at index 2", True,
         {"x": [0, 5, 0, 5], "n": 4.8, "p": 0.45, "loc": 0}),
        ("increasing x with array p crossing 0.5 downward", True,
         {"x": [1, 2], "n": 4.8, "p": [0.9, 0.1], "loc": 0}),
        ("non-integer x with CDF>0.5", True,
         {"x": [5.5, 8.2], "n": 4.8, "p": 0.45, "loc": 0}),
        ("sorted issue example: all CDF<=0.5 precede CDF>0.5", False,
         {"x": [0, 0, 5, 5], "n": 4.8, "p": 0.45, "loc": 0}),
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


def _broadcast_triples(p):
    xs = p["x"] if isinstance(p["x"], list) else [p["x"]]
    if xs and isinstance(xs[0], list):
        xs = [v for row in xs for v in row]
    k = len(xs)
    ns = p["n"] if isinstance(p["n"], list) else [p["n"]] * k
    ps = p["p"] if isinstance(p["p"], list) else [p["p"]] * k
    loc = p.get("loc", 0)
    return [(x - loc, n, prob) for x, n, prob in zip(xs, ns, ps)]


def _nbinom_logcdf(x_shifted, n, prob):
    if x_shifted < 0:
        return float("-inf")
    k_max = math.floor(x_shifted)
    mass = prob ** n
    cdf = mass
    for k in range(1, k_max + 1):
        mass *= (n + k - 1) * (1.0 - prob) / k
        cdf += mass
    if cdf <= 0.5:
        return float("-inf") if cdf <= 0.0 else math.log(cdf)
    # Sum upper tail directly to avoid catastrophic cancellation near CDF = 1.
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
