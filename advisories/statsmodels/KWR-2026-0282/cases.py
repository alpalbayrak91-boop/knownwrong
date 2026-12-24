"""The score risk-ratio interval is silently wrong or complex when count1 > 0 and count2 == nobs2."""
import math


def cases():
    return [
        ("7/10 vs 10/10, default", True, {"c1": 7, "n1": 10, "c2": 10, "n2": 10, "alpha": 0.05, "correction": True}),
        ("15/20 vs 20/20, correction=False", True, {"c1": 15, "n1": 20, "c2": 20, "n2": 20, "alpha": 0.05, "correction": False}),
        ("1/10 vs 10/10, default", True, {"c1": 1, "n1": 10, "c2": 10, "n2": 10, "alpha": 0.05, "correction": True}),
        ("10/10 vs 10/10, both at nobs", True, {"c1": 10, "n1": 10, "c2": 10, "n2": 10, "alpha": 0.05, "correction": True}),
        ("7/10 vs 10/10, alpha=0.10", True, {"c1": 7, "n1": 10, "c2": 10, "n2": 10, "alpha": 0.10, "correction": True}),
        ("second count one below nobs", False, {"c1": 7, "n1": 10, "c2": 9, "n2": 10, "alpha": 0.05, "correction": True}),
        ("second count one below nobs, n=20", False, {"c1": 15, "n1": 20, "c2": 19, "n2": 20, "alpha": 0.05, "correction": False}),
        ("both counts one below nobs", False, {"c1": 9, "n1": 10, "c2": 9, "n2": 10, "alpha": 0.05, "correction": True}),
    ]


def observed(p):
    from statsmodels.stats.proportion import confint_proportions_2indep

    low, upp = confint_proportions_2indep(
        p["c1"], p["n1"], p["c2"], p["n2"],
        compare="ratio", method="score",
        alpha=p.get("alpha", 0.05),
        correction=p.get("correction", True),
    )
    return [float(x.real) if x.imag == 0 else complex(x) for x in (low, upp)]


def _norm_isf(p):
    lo, hi = -10.0, 10.0
    sqrt2 = math.sqrt(2.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        sf = 0.5 * math.erfc(mid / sqrt2)
        if sf > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _constrained_probs(c1, n1, c2, n2, ratio):
    q_edge = min(1.0, 1.0 / ratio)
    d_edge = (c1 + c2) / q_edge
    interior = False
    if c1 < n1:
        den = 1.0 - ratio * q_edge
        if den <= 0.0:
            interior = True
        else:
            d_edge -= ratio * (n1 - c1) / den
    if c2 < n2:
        den = 1.0 - q_edge
        if den <= 0.0:
            interior = True
        else:
            d_edge -= (n2 - c2) / den
    if not interior and d_edge >= 0.0:
        q = q_edge
    else:
        lo, hi = 0.0, q_edge
        for _ in range(80):
            q = (lo + hi) / 2.0
            deriv = (c1 + c2) / q
            if c1 < n1:
                deriv -= ratio * (n1 - c1) / (1.0 - ratio * q)
            if c2 < n2:
                deriv -= (n2 - c2) / (1.0 - q)
            if deriv > 0.0:
                lo = q
            else:
                hi = q
        q = (lo + hi) / 2.0
    return min(1.0, ratio * q), q


def _pearson_term(count, nobs, prob):
    if prob == 0.0:
        return 0.0 if count == 0 else math.inf
    if prob == 1.0:
        return 0.0 if count == nobs else math.inf
    return (count - nobs * prob) ** 2 / (nobs * prob * (1.0 - prob))


def _score_pvalue(c1, n1, c2, n2, ratio, correction):
    p1, p2 = _constrained_probs(c1, n1, c2, n2, ratio)
    stat = _pearson_term(c1, n1, p1) + _pearson_term(c2, n2, p2)
    if correction:
        stat *= (n1 + n2 - 1.0) / (n1 + n2)
    return math.erfc(math.sqrt(stat / 2.0))


def expected(p):
    c1, n1, c2, n2 = p["c1"], p["n1"], p["c2"], p["n2"]
    alpha = p.get("alpha", 0.05)
    correction = p.get("correction", True)
    if c1 == n1 and c2 == n2:
        z2 = _norm_isf(alpha / 2.0) ** 2
        if correction:
            z2 *= (n1 + n2) / (n1 + n2 - 1.0)
        return [n1 / (n1 + z2), 1.0 + z2 / n2]

    def f(log_ratio):
        return _score_pvalue(c1, n1, c2, n2, math.exp(log_ratio), correction) - alpha

    log_inside = math.log((c1 / n1) / (c2 / n2))
    lo, hi = log_inside - 1.0, log_inside
    while f(lo) > 0.0:
        lo -= 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    low = math.exp((lo + hi) / 2.0)

    lo, hi = log_inside, log_inside + 1.0
    while f(hi) > 0.0:
        hi += 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    upp = math.exp((lo + hi) / 2.0)
    return [low, upp]


def same(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, complex) and x.imag != 0.0:
            return False
        if isinstance(y, complex) and y.imag != 0.0:
            return False
        xf, yf = float(x.real), float(y.real)
        if math.isnan(xf) or math.isnan(yf):
            if not (math.isnan(xf) and math.isnan(yf)):
                return False
            continue
        if math.isinf(xf) or math.isinf(yf):
            if xf != yf:
                return False
        elif abs(xf - yf) > 1e-4 * max(1.0, abs(yf)):
            return False
    return True
