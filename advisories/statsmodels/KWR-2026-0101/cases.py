"""Wrong Miettinen-Nurminen constrained MLE for nonzero risk differences (compare='diff').

The cubic's linear coefficient uses count2 where nobs2 belongs. For an interior
restricted MLE, the returned root and score statistic are wrong when compare='diff',
value != 0, and count2 < nobs2.
"""
import math


def cases():
    return [
        ("score_test diff 0.2, 7/34 vs 1/34", True,
         {"fn": "score_test", "compare": "diff", "x1": 7, "n1": 34, "x0": 1, "n0": 34, "d": 0.2}),
        ("score_test diff -0.2, 2/30 vs 3/30", True,
         {"fn": "score_test", "compare": "diff", "x1": 2, "n1": 30, "x0": 3, "n0": 30, "d": -0.2}),
        ("test_prop score diff 0.1, 12/50 vs 5/50", True,
         {"fn": "test_prop", "compare": "diff", "x1": 12, "n1": 50, "x0": 5, "n0": 50, "d": 0.1}),
        ("score_test zero diff uses pooled shortcut", False,
         {"fn": "score_test", "compare": "diff", "x1": 7, "n1": 34, "x0": 1, "n0": 34, "d": 0.0}),
        ("score_test ratio 2.0 unaffected", False,
         {"fn": "score_test", "compare": "ratio", "x1": 7, "n1": 34, "x0": 1, "n0": 34, "d": 2.0}),
        ("test_prop score count2 == nobs2 unaffected", False,
         {"fn": "test_prop", "compare": "diff", "x1": 7, "n1": 34, "x0": 34, "n0": 34, "d": 0.2}),
    ]


def _term(num, den):
    return 0.0 if num == 0 else num / den


def _p0_mle(x1, n1, x0, n0, d, compare):
    if compare == "diff":
        if d == 0:
            p0 = (x1 + x0) / (n1 + n0)
            return p0, p0
        lo, hi = max(0.0, -d), min(1.0, 1.0 - d)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            p1 = mid + d
            s = _term(x1, p1) - _term(n1 - x1, 1.0 - p1) + _term(x0, mid) - _term(n0 - x0, 1.0 - mid)
            if s > 0:
                lo = mid
            else:
                hi = mid
        p0 = 0.5 * (lo + hi)
        return p0, p0 + d
    if compare == "ratio":
        if d == 1:
            p0 = (x1 + x0) / (n1 + n0)
            return p0, p0
        lo, hi = 0.0, min(1.0, 1.0 / d)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            p1 = d * mid
            s = d * (_term(x1, p1) - _term(n1 - x1, 1.0 - p1)) + _term(x0, mid) - _term(n0 - x0, 1.0 - mid)
            if s > 0:
                lo = mid
            else:
                hi = mid
        p0 = 0.5 * (lo + hi)
        return p0, d * p0
    # odds-ratio
    if d == 1:
        p0 = (x1 + x0) / (n1 + n0)
        return p0, p0
    lo, hi = 0.0, 1.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        denom = 1.0 - mid + d * mid
        p1 = d * mid / denom
        dp1 = d / (denom * denom)
        s = dp1 * (_term(x1, p1) - _term(n1 - x1, 1.0 - p1)) + _term(x0, mid) - _term(n0 - x0, 1.0 - mid)
        if s > 0:
            lo = mid
        else:
            hi = mid
    p0 = 0.5 * (lo + hi)
    return p0, d * p0 / (1.0 - p0 + d * p0)


def expected(p):
    x1, n1, x0, n0, d, cmp_ = p["x1"], p["n1"], p["x0"], p["n0"], p["d"], p["compare"]
    p0, p1 = _p0_mle(x1, n1, x0, n0, d, cmp_)
    if p["fn"] == "score_test":
        return float(p0)
    nobs = n1 + n0
    corr = nobs / (nobs - 1.0)
    if cmp_ == "diff":
        var = (p1 * (1.0 - p1) / n1 + p0 * (1.0 - p0) / n0) * corr
        return float(((x1 / n1 - x0 / n0) - d) / math.sqrt(var))
    if cmp_ == "ratio":
        var = (p1 * (1.0 - p1) / n1 + (d ** 2) * p0 * (1.0 - p0) / n0) * corr
        return float((x1 / n1 - d * x0 / n0) / math.sqrt(var))
    var = 1.0 / (1.0 / (n1 * p1 * (1.0 - p1)) + 1.0 / (n0 * p0 * (1.0 - p0))) * corr
    return float((x1 - n1 * p1) / math.sqrt(var))


def observed(p):
    from statsmodels.stats.proportion import (
        score_test_proportions_2indep,
        test_proportions_2indep,
    )
    if p["fn"] == "score_test":
        res = score_test_proportions_2indep(
            p["x1"], p["n1"], p["x0"], p["n0"], value=p["d"], compare=p["compare"])
        return float(res.prop2_null)
    res = test_proportions_2indep(
        p["x1"], p["n1"], p["x0"], p["n0"], value=p["d"], compare=p["compare"], method="score", correction=True)
    return float(res.statistic)


def same(a, b):
    # Allow 1e-9 absolute tolerance when the true score statistic is exactly 0
    # and bisection rounding yields ~1e-15.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
