"""scipy.stats.truncnorm.cdf and .sf return 0 or lose precision in far tails (a in [7, 30] / b in [-30, -7])."""
import math


def cases():
    return [
        ("cdf interval [13, 15], x = 14", True, {"fn": "cdf", "a": 13.0, "b": 15.0, "x": 14.0}),
        ("cdf interval [10, 12], x = 11", True, {"fn": "cdf", "a": 10.0, "b": 12.0, "x": 11.0}),
        ("cdf interval [20, 22], x = 21", True, {"fn": "cdf", "a": 20.0, "b": 22.0, "x": 21.0}),
        ("cdf with loc=100, scale=2", True, {"fn": "cdf", "a": 10.0, "b": 12.0, "x": 122.0, "loc": 100.0, "scale": 2.0}),
        ("sf lower tail [-12, -10], x = -11", True, {"fn": "sf", "a": -12.0, "b": -10.0, "x": -11.0}),
        ("cdf interval [13, 15], x = b (upper endpoint)", False, {"fn": "cdf", "a": 13.0, "b": 15.0, "x": 15.0}),
        ("cdf interval [13, 15], x = a (lower endpoint)", False, {"fn": "cdf", "a": 13.0, "b": 15.0, "x": 13.0}),
        ("cdf interval [32, 34], x = 33 (above tail threshold 30)", False, {"fn": "cdf", "a": 32.0, "b": 34.0, "x": 33.0}),
        ("cdf interval [-2, 2], x = 0", False, {"fn": "cdf", "a": -2.0, "b": 2.0, "x": 0.0}),
        ("sf upper tail [10, 12], x = 11", False, {"fn": "sf", "a": 10.0, "b": 12.0, "x": 11.0}),
    ]


def observed(p):
    from scipy.stats import truncnorm
    loc = p.get("loc", 0.0)
    scale = p.get("scale", 1.0)
    dist = truncnorm(p["a"], p["b"], loc=loc, scale=scale)
    fn = p.get("fn", "cdf")
    return float(dist.sf(p["x"]) if fn == "sf" else dist.cdf(p["x"]))


def expected(p):
    # Standardized z = (x - loc) / scale on [a, b].
    # Use upper tail Q(t) = 0.5 * erfc(t / sqrt(2)) when a > 0, and
    # lower tail Phi(t) = 0.5 * erfc(-t / sqrt(2)) when b < 0, to avoid cancellation.
    def q(t):
        return 0.5 * math.erfc(t / math.sqrt(2.0))

    def phi(t):
        return 0.5 * math.erfc(-t / math.sqrt(2.0))

    a, b = p["a"], p["b"]
    z = (p["x"] - p.get("loc", 0.0)) / p.get("scale", 1.0)
    fn = p.get("fn", "cdf")

    if fn == "sf":
        if z <= a:
            return 1.0
        if z >= b:
            return 0.0
        if a > 0:
            return (q(z) - q(b)) / (q(a) - q(b))
        if b < 0:
            return (phi(b) - phi(z)) / (phi(b) - phi(a))
        return (phi(b) - phi(z)) / (phi(b) - phi(a))

    if z <= a:
        return 0.0
    if z >= b:
        return 1.0
    if a > 0:
        return (q(a) - q(z)) / (q(a) - q(b))
    return (phi(z) - phi(a)) / (phi(b) - phi(a))


def same(a, b):
    # Tolerance 1e-4 separates catastrophic cancellation / 0.0 from normal tail rounding.
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-4)
    return a == b
