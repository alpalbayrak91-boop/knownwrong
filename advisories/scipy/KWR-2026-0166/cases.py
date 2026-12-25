"""scipy.stats.truncnorm.cdf and .sf return 0 or lose precision in tails when interval normal mass < 2.5e-12."""
import math


def cases():
    return [
        ("cdf interval [13, 15], x = 14", True, {"fn": "cdf", "a": 13.0, "b": 15.0, "x": 14.0}),
        ("cdf interval [10, 12], x = 11", True, {"fn": "cdf", "a": 10.0, "b": 12.0, "x": 11.0}),
        ("cdf exact upper threshold [30, 32], x = 31", True, {"fn": "cdf", "a": 30.0, "b": 32.0, "x": 31.0}),
        ("cdf narrow interval below 7 [6.5, 6.501], x = 6.5005", True, {"fn": "cdf", "a": 6.5, "b": 6.501, "x": 6.5005}),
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
        return (phi(b) - phi(z)) / (phi(b) - phi(a))

    if z <= a:
        return 0.0
    if z >= b:
        return 1.0
    if a > 0:
        return (q(a) - q(z)) / (q(a) - q(b))
    return (phi(z) - phi(a)) / (phi(b) - phi(a))


def same(a, b):
    # Absolute tolerance 1e-4 matches the IEEE-754 float64 rounding bound
    # |(ndtr(z) - ndtr(a)) / delta - true| <= 2.22e-16 / delta < 1e-4 for delta >= 2.5e-12.
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-4)
    return a == b
