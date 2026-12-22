"""combine_effects(method_re="pm") returns tau2 = 0 when tau2_start is above the positive root."""
import math


def cases():
    return [
        # equal variances: Q(tau2) = 2 / (0.1 + tau2), root at tau2 = 0.9
        ("equal variances, start 1.0", True,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "start": 1.0}),
        ("equal variances, start 2.0", True,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "start": 2.0}),
        # warm start from the full-sample tau2 (0.1066) on the leave-one-out subset
        ("warm start above root", True,
         {"effect": [0.25, 0.30, 0.45, 0.60, 1.20],
          "variance": [0.03, 0.05, 0.04, 0.03, 0.05], "start": 0.10661455512156243}),
        # near misses: start at or below the root, and a homogeneous dataset
        ("equal variances, start 0.5 (below root)", False,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "start": 0.5}),
        ("equal variances, start 0.0", False,
         {"effect": [0.0, 1.0, 2.0], "variance": [0.1, 0.1, 0.1], "start": 0.0}),
        ("homogeneous data, start 1.0 (no positive root)", False,
         {"effect": [1.0, 1.0, 1.0], "variance": [0.1, 0.1, 0.1], "start": 1.0}),
    ]


def expected(p):
    # Paule-Mandel: tau2 >= 0 solves Q(tau2) = k - 1, where
    #   Q(tau2) = sum_i w_i (y_i - ybar)^2,  w_i = 1 / (v_i + tau2),
    #   ybar = sum_i w_i y_i / sum_i w_i.
    # Q is continuous and strictly decreasing in tau2, so the truncated solution is
    # 0 if Q(0) <= k - 1, otherwise the unique positive root, found here by bisection.
    y, v = p["effect"], p["variance"]
    k = len(y)

    def q(tau2):
        w = [1.0 / (vi + tau2) for vi in v]
        ybar = sum(wi * yi for wi, yi in zip(w, y)) / sum(w)
        return sum(wi * (yi - ybar) ** 2 for wi, yi in zip(w, y))

    target = k - 1
    if q(0.0) <= target:
        return 0.0
    lo, hi = 0.0, 1.0
    while q(hi) > target:          # expand until the bracket contains the root
        hi *= 2.0
    for _ in range(200):           # bisection to machine precision
        mid = 0.5 * (lo + hi)
        if q(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def observed(p):
    import numpy as np
    from statsmodels.stats.meta_analysis import combine_effects
    res = combine_effects(
        np.asarray(p["effect"], dtype=float),
        np.asarray(p["variance"], dtype=float),
        method_re="pm",
        tau2_start=p["start"],
        atol=1e-10,
    )
    return float(res.tau2)
