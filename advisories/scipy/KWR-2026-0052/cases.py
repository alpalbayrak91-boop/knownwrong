"""scipy.stats.t with df=inf must reduce to the normal distribution (gh-14777)."""
import math


def cases():
    return [
        ("sf, df=inf, x below loc", True, {"x": 2.0, "loc": 3.0, "scale": 1.0, "df": float("inf"), "fn": "sf"}),
        ("cdf, df=inf, x above loc", True, {"x": 5.0, "loc": 3.0, "scale": 2.0, "df": float("inf"), "fn": "cdf"}),
        ("sf, df=inf, x above loc", True, {"x": 4.0, "loc": 0.0, "scale": 1.0, "df": float("inf"), "fn": "sf"}),
        ("cdf, df=inf, x below loc", True, {"x": -1.0, "loc": 0.0, "scale": 1.0, "df": float("inf"), "fn": "cdf"}),
        ("pdf, df=inf, x off loc", True, {"x": 4.0, "loc": 3.0, "scale": 1.0, "df": float("inf"), "fn": "pdf"}),
        ("cdf, df=inf, x at loc is accidentally 0.5", False, {"x": 3.0, "loc": 3.0, "scale": 1.0, "df": float("inf"), "fn": "cdf"}),
        ("sf, df=99999, x below loc", False, {"x": 2.0, "loc": 3.0, "scale": 1.0, "df": 99999.0, "fn": "sf"}),
        ("cdf, df=1000, x above loc", False, {"x": 5.0, "loc": 3.0, "scale": 2.0, "df": 1000.0, "fn": "cdf"}),
        ("pdf, df=1000, x at loc", False, {"x": 3.0, "loc": 3.0, "scale": 1.0, "df": 1000.0, "fn": "pdf"}),
    ]


def observed(p):
    from scipy.stats import t
    return float(getattr(t, p["fn"])(p["x"], p["df"], loc=p["loc"], scale=p["scale"]))


def expected(p):
    # Documented limit: as df -> infinity the Student t distribution tends to the
    # standard normal distribution, so with loc and scale it is N(loc, scale**2).
    # For df = inf the value is therefore the normal cdf/sf/pdf, computed here in
    # closed form with math.erf and math.exp.
    z = (p["x"] - p["loc"]) / p["scale"]
    if p["fn"] == "cdf":
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    if p["fn"] == "sf":
        return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
    return math.exp(-0.5 * z * z) / (p["scale"] * math.sqrt(2.0 * math.pi))


def same(a, b):
    # Finite df is not the normal limit: the t distribution differs from the normal
    # by O(1/df), so for df=1000 the correct value is the t value, not the normal one.
    # Compare with a tolerance loose enough for the t-vs-normal gap at these df.
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return abs(a - b) <= 1e-3 * max(1.0, abs(b))
    return a == b
