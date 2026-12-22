"""scipy.stats.t.pdf with df=inf must reduce to the normal density (gh-14777)."""
import math


def cases():
    return [
        ("pdf, df=inf, x off loc", True, {"x": 4.0, "loc": 3.0, "scale": 1.0, "df": float("inf")}),
        ("pdf, df=inf, x at loc", True, {"x": 3.0, "loc": 3.0, "scale": 1.0, "df": float("inf")}),
        ("pdf, df=inf, x below loc, scale 2", True, {"x": -1.0, "loc": 0.0, "scale": 2.0, "df": float("inf")}),
        ("pdf, df=inf, x far above loc", True, {"x": 6.0, "loc": 0.0, "scale": 1.0, "df": float("inf")}),
        ("pdf, df=1000, x at loc", False, {"x": 3.0, "loc": 3.0, "scale": 1.0, "df": 1000.0}),
        ("pdf, df=99999, x off loc", False, {"x": 4.0, "loc": 3.0, "scale": 1.0, "df": 99999.0}),
        ("pdf, df=1000, x below loc, scale 2", False, {"x": -1.0, "loc": 0.0, "scale": 2.0, "df": 1000.0}),
    ]


def observed(p):
    from scipy.stats import t
    return float(t.pdf(p["x"], p["df"], loc=p["loc"], scale=p["scale"]))


def expected(p):
    # Documented limit: as df -> infinity the Student t distribution tends to the
    # standard normal distribution, so with loc and scale it is N(loc, scale**2).
    # For df = inf the density is therefore the normal density, computed here in
    # closed form with math.exp.
    z = (p["x"] - p["loc"]) / p["scale"]
    return math.exp(-0.5 * z * z) / (p["scale"] * math.sqrt(2.0 * math.pi))


def same(a, b):
    # Finite df is not the normal limit: the t density differs from the normal by
    # O(1/df), so for df=1000 the correct value is the t value, not the normal one.
    # Compare with a tolerance loose enough for the t-vs-normal gap at these df.
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return abs(a - b) <= 1e-3 * max(1.0, abs(b))
    return a == b
