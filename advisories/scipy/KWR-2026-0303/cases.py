"""scipy.special.j0 loses the large-x phase shift when x - pi/4 is rounded."""
import math


def cases():
    return [
        ("x = 1/eps", True, {"x": 1.0 / 2.220446049250313e-16}),
        ("x = 1e16", True, {"x": 1e16}),
        ("x = 1e17", True, {"x": 1e17}),
        ("x = 1e18", True, {"x": 1e18}),
        ("below the failure regime, x = 1", False, {"x": 1.0}),
        ("below the failure regime, x = 5", False, {"x": 5.0}),
        ("below the failure regime, x = 10", False, {"x": 10.0}),
    ]


def observed(p):
    from scipy.special import j0
    return float(j0(p["x"]))


def expected(p):
    x = p["x"]
    if x <= 10.0:
        # The defining power series is
        # J0(x) = sum_k (-1)^k (x^2/4)^k / (k!)^2.
        # Each term follows from the previous one by multiplication by
        # -(x^2/4)/k^2. Sixty terms are ample here, and fsum limits the
        # effect of cancellation at x = 10.
        terms = [1.0]
        for k in range(1, 60):
            terms.append(terms[-1] * (-0.25 * x * x) / (k * k))
        return math.fsum(terms)

    # The leading large-x asymptotic is
    # J0(x) = sqrt(2/(pi*x)) * cos(x - pi/4) + O(x^-3/2).
    # At these enormous x values the omitted relative correction is O(1/x),
    # far below the comparison tolerance. Rewrite the phase using
    # cos(x - pi/4) = (cos(x) + sin(x))/sqrt(2), avoiding the rounded
    # subtraction x - pi/4 that caused the bug.
    return math.sqrt(1.0 / (math.pi * x)) * (math.cos(x) + math.sin(x))
