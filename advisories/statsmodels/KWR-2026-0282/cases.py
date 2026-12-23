"""The score risk-ratio interval is wrong when exactly one count equals nobs."""
import math


def cases():
    return [
        ("7/10 vs 10/10", True, {"c1": 7, "n1": 10, "c2": 10, "n2": 10}),
        ("15/20 vs 20/20", True, {"c1": 15, "n1": 20, "c2": 20, "n2": 20}),
        ("10/10 vs 7/10", True, {"c1": 10, "n1": 10, "c2": 7, "n2": 10}),
        ("second count one below nobs", False, {"c1": 7, "n1": 10, "c2": 9, "n2": 10}),
        ("second count one below nobs, n=20", False, {"c1": 15, "n1": 20, "c2": 19, "n2": 20}),
        ("first count one below nobs", False, {"c1": 9, "n1": 10, "c2": 7, "n2": 10}),
    ]


def observed(p):
    from statsmodels.stats.proportion import confint_proportions_2indep
    low, upp = confint_proportions_2indep(
        p["c1"], p["n1"], p["c2"], p["n2"],
        compare="ratio", method="score",
    )
    # Affected releases can return complex limits; their real parts are wrong too.
    return [float(low.real), float(upp.real)]


def _constrained_probs(c1, n1, c2, n2, ratio):
    """Maximize the binomial likelihood subject to p1 = ratio * p2."""
    q_edge = min(1.0, 1.0 / ratio)  # largest feasible q = p2
    d_edge = (c1 + c2) / q_edge
    interior = False

    # Derivative of the log-likelihood at the upper edge. A failure term whose
    # probability tends to one makes this derivative -inf. Without that term,
    # a nonnegative derivative means that the maximum is on the boundary.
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
        # The log-likelihood is concave, so its derivative has one zero.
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
        # For an all-event group this term tends to zero at the boundary.
        return 0.0 if count == nobs else math.inf
    return (count - nobs * prob) ** 2 / (nobs * prob * (1.0 - prob))


def _score_pvalue(c1, n1, c2, n2, ratio):
    p1, p2 = _constrained_probs(c1, n1, c2, n2, ratio)
    stat = (_pearson_term(c1, n1, p1)
            + _pearson_term(c2, n2, p2))
    # Default correction=True multiplies the score statistic by (N - 1) / N.
    stat *= (n1 + n2 - 1.0) / (n1 + n2)
    # Chi-square(1) survival function.
    return math.erfc(math.sqrt(stat / 2.0))


def expected(p):
    # The score method inverts the score test: the interval contains the ratios
    # not rejected at alpha, so each limit satisfies pvalue(ratio) = alpha.
    c1, n1, c2, n2 = p["c1"], p["n1"], p["c2"], p["n2"]
    alpha = 0.05
    log_est = math.log((c1 / n1) / (c2 / n2))

    def f(log_ratio):
        return _score_pvalue(
            c1, n1, c2, n2, math.exp(log_ratio)
        ) - alpha

    # Bracket and bisect the lower root; f is positive inside the interval.
    lo, hi = log_est - 1.0, log_est
    while f(lo) > 0.0:
        lo -= 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    low = math.exp((lo + hi) / 2.0)

    # Bracket and bisect the upper root.
    lo, hi = log_est, log_est + 1.0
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
    # Both implementations obtain the limits by numerical root finding.
    return all(abs(x - y) <= 1e-4 * max(1.0, abs(y))
               for x, y in zip(a, b))
