"""scipy.stats.pearsonr uses the wrong tail for one-sided p-values when r < 0 and n >= 3."""
import math


def cases():
    return [
        ("negative r=-0.5, n=3, less", True,
         {"x": [0, 1, 2], "y": [2, 0, 1], "alt": "less"}),
        ("negative r=-0.5, n=3, greater", True,
         {"x": [0, 1, 2], "y": [2, 0, 1], "alt": "greater"}),
        ("negative r, n=5, less", True,
         {"x": [1, 2, 3, 4, 5], "y": [5, 3, 4, 2, 1], "alt": "less"}),
        ("negative exact r=-1, n=4, greater", True,
         {"x": [1, 2, 3, 4], "y": [4, 3, 2, 1], "alt": "greater"}),
        ("positive r=0.5, n=3, less", False,
         {"x": [0, 1, 2], "y": [1, 0, 2], "alt": "less"}),
        ("zero correlation, n=4, less", False,
         {"x": [0, 1, 0, 1], "y": [0, 0, 1, 1], "alt": "less"}),
        ("negative r, n=3, two-sided", False,
         {"x": [0, 1, 2], "y": [2, 0, 1], "alt": "two-sided"}),
        ("n=2, r=-1, less (short-circuits to 1.0)", False,
         {"x": [0, 1], "y": [1, 0], "alt": "less"}),
    ]


def _betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b) via Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    f = d
    for m in range(1, 250):
        m2 = 2 * m
        num = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + num * d
        c = 1.0 + num / c
        d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= d * c
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + num * d
        c = 1.0 + num / c
        d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
        c = 1e-30 if abs(c) < 1e-30 else c
        delta = d * c
        f *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return front * f


def observed(p):
    import inspect
    import numpy as np
    from scipy.stats import pearsonr

    dt = p.get("dtype")
    x = np.asarray(p["x"], dtype=dt) if dt else p["x"]
    y = np.asarray(p["y"], dtype=dt) if dt else p["y"]

    if "alternative" in inspect.signature(pearsonr).parameters:
        result = pearsonr(x, y, alternative=p["alt"])
        return float(result.pvalue)

    r, two_sided = pearsonr(x, y)
    r = float(r)
    two_sided = float(two_sided)
    if len(p["x"]) == 2:
        return 1.0
    half = two_sided / 2.0
    cdf = half if r < 0 else 1.0 - half
    if p["alt"] == "less":
        return cdf
    if p["alt"] == "greater":
        return 1.0 - cdf
    return two_sided


def expected(p):
    x, y = p["x"], p["y"]
    n = len(x)
    if n == 2:
        return 1.0
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    if abs(r) >= 1.0:
        cdf = 0.0 if r < 0 else 1.0
    else:
        ab = n / 2.0 - 1.0
        cdf = _betainc(ab, ab, (r + 1.0) / 2.0)

    if p["alt"] == "less":
        return cdf
    if p["alt"] == "greater":
        return 1.0 - cdf
    return 2.0 * min(cdf, 1.0 - cdf)


def same(a, b):
    # float32 inputs introduce ~1e-6 rounding in sample r and hence in the beta CDF.
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
    return a == b
