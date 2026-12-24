"""combine_effects(method_re="pm" or "iterated") returns tau2 = 0 when tau2_start exceeds the positive root."""


def _pm_root(y, v):
    k = len(y)

    def q(tau2):
        w = [1.0 / (vi + tau2) for vi in v]
        ybar = sum(wi * yi for wi, yi in zip(w, y)) / sum(w)
        return sum(wi * (yi - ybar) ** 2 for wi, yi in zip(w, y))

    target = k - 1
    if q(0.0) <= target:
        return 0.0
    lo, hi = 0.0, 1.0
    while q(hi) > target:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if q(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cases():
    return [
        ("pm, equal variances, start 1.0", True,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "method_re": "pm", "start": 1.0}),
        ("iterated (default), equal variances, start 1.0", True,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "method_re": "iterated", "start": 1.0}),
        ("pm, slightly above root (0.9 + 1e-4)", True,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "method_re": "pm", "start": 0.9001}),
        ("warm start above root", True,
         {"effect": [0.25, 0.30, 0.45, 0.60, 1.20],
          "variance": [0.03, 0.05, 0.04, 0.03, 0.05], "method_re": "pm", "start": 0.10661455512156243}),
        ("omitted method_re (default iterated), start 2.0", True,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "method_re": None, "start": 2.0}),
        ("pm, start 0.5 (below root)", False,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "method_re": "pm", "start": 0.5}),
        ("iterated, start 0.0", False,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "method_re": "iterated", "start": 0.0}),
        ("homogeneous data, start 1.0 (no positive root)", False,
         {"effect": [1.0, 1.0, 1.0], "variance": [0.1, 0.1, 0.1], "method_re": "pm", "start": 1.0}),
        ("dl ignores tau2_start", False,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "method_re": "dl", "start": 0.0}),
    ]


def expected(p):
    y, v = p["effect"], p["variance"]
    method = p["method_re"] or "iterated"
    if method == "dl":
        w = [1.0 / vi for vi in v]
        sw = sum(w)
        ybar = sum(wi * yi for wi, yi in zip(w, y)) / sw
        q = sum(wi * (yi - ybar) ** 2 for wi, yi in zip(w, y))
        c = sw - sum(wi * wi for wi in w) / sw
        return (q - (len(y) - 1)) / c
    return _pm_root(y, v)


def observed(p):
    import numpy as np
    from statsmodels.stats.meta_analysis import combine_effects

    eff = np.asarray(p["effect"], dtype=float)
    var = np.asarray(p["variance"], dtype=float)
    method = p["method_re"]
    if method is None:
        res = combine_effects(eff, var, tau2_start=p["start"])
    elif method in ("pm", "iterated"):
        res = combine_effects(eff, var, method_re=method, tau2_start=p["start"])
    else:
        res = combine_effects(eff, var, method_re=method)
    return float(res.tau2)


def same(a, b):
    import math
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= max(1e-5, 1e-4 * abs(b))
