"""scipy.stats.truncnorm.cdf returns 0 at interior points when the interval is far in the upper tail."""
import math


def cases():
    return [
        ("interval [13, 15], x = 14", True, {"a": 13.0, "b": 15.0, "x": 14.0}),
        ("interval [10, 12], x = 11", True, {"a": 10.0, "b": 12.0, "x": 11.0}),
        ("interval [20, 22], x = 21", True, {"a": 20.0, "b": 22.0, "x": 21.0}),
        ("interval [13, 15], x = b (upper endpoint)", False, {"a": 13.0, "b": 15.0, "x": 15.0}),
        ("interval [13, 15], x = a (lower endpoint)", False, {"a": 13.0, "b": 15.0, "x": 13.0}),
        ("interval [-2, 2], x = 0", False, {"a": -2.0, "b": 2.0, "x": 0.0}),
        ("interval [0, 1], x = 0.5", False, {"a": 0.0, "b": 1.0, "x": 0.5}),
        ("interval [1, 3], x = 2", False, {"a": 1.0, "b": 3.0, "x": 2.0}),
    ]


def observed(p):
    from scipy.stats import truncnorm
    return float(truncnorm(p["a"], p["b"]).cdf(p["x"]))


def expected(p):
    # Definition of the truncated normal CDF on [a, b]:
    #   F(x) = (Phi(x) - Phi(a)) / (Phi(b) - Phi(a)), with F(x) = 0 for x <= a and 1 for x >= b.
    # For large positive bounds Phi saturates at 1, so use the symmetry Phi(t) = 1 - Phi(-t)
    # and the upper tail Q(t) = 1 - Phi(t) = 0.5 * erfc(t / sqrt(2)), which stays accurate
    # for large t. Then Phi(x) - Phi(a) = Q(a) - Q(x) and Phi(b) - Phi(a) = Q(a) - Q(b).
    def q(t):
        return 0.5 * math.erfc(t / math.sqrt(2.0))

    a, b, x = p["a"], p["b"], p["x"]
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    if a > 0:
        return (q(a) - q(x)) / (q(a) - q(b))
    # For intervals not far in the upper tail the direct form is well conditioned.
    def phi(t):
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))

    return (phi(x) - phi(a)) / (phi(b) - phi(a))
