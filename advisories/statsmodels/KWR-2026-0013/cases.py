"""_std_2prop_power omitted ratio when computing std_null, and power_proportions_2indep hardcoded ratio=1."""
import math


def cases():
    return [
        ("samplesize, ratio 2", True,
         {"fn": "samplesize", "p1": 0.2, "p2": 0.1, "ratio": 2.0, "power": 0.8, "alpha": 0.05, "alternative": "two-sided"}),
        ("samplesize, ratio 0.5, one-sided", True,
         {"fn": "samplesize", "p1": 0.2, "p2": 0.1, "ratio": 0.5, "power": 0.8, "alpha": 0.05, "alternative": "larger"}),
        ("power, ratio 2", True,
         {"fn": "power", "p1": 0.2, "p2": 0.1, "ratio": 2.0, "nobs1": 150, "alpha": 0.05, "alternative": "two-sided"}),
        ("power, ratio 0.5, one-sided", True,
         {"fn": "power", "p1": 0.1, "p2": 0.2, "ratio": 0.5, "nobs1": 150, "alpha": 0.05, "alternative": "smaller"}),
        ("samplesize, ratio 1", False,
         {"fn": "samplesize", "p1": 0.2, "p2": 0.1, "ratio": 1.0, "power": 0.8, "alpha": 0.05, "alternative": "two-sided"}),
        ("power, ratio 1", False,
         {"fn": "power", "p1": 0.2, "p2": 0.1, "ratio": 1.0, "nobs1": 150, "alpha": 0.05, "alternative": "two-sided"}),
        ("power, ratio 1, one-sided", False,
         {"fn": "power", "p1": 0.35, "p2": 0.2, "ratio": 1.0, "nobs1": 120, "alpha": 0.01, "alternative": "larger"}),
    ]


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _z(p):
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def observed(p):
    from statsmodels.stats.proportion import (
        power_proportions_2indep,
        samplesize_proportions_2indep_onetail,
    )
    diff = p["p1"] - p["p2"]
    if p["fn"] == "samplesize":
        return float(samplesize_proportions_2indep_onetail(
            diff, p["p2"], power=p["power"], ratio=p["ratio"], alpha=p["alpha"], alternative=p["alternative"]))
    return float(power_proportions_2indep(
        diff, p["p2"], nobs1=p["nobs1"], ratio=p["ratio"], alpha=p["alpha"], alternative=p["alternative"]).power)


def expected(p):
    p1, p2, ratio, alpha, alt = p["p1"], p["p2"], p["ratio"], p["alpha"], p["alternative"]
    diff = p1 - p2
    p_pooled = (p1 + ratio * p2) / (1.0 + ratio)
    std_null = math.sqrt(p_pooled * (1.0 - p_pooled) * (1.0 + 1.0 / ratio))
    std_alt = math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2) / ratio)
    if p["fn"] == "samplesize":
        z_alpha = _z(1.0 - alpha / 2.0) if alt == "two-sided" else _z(1.0 - alpha)
        z_beta = _z(p["power"])
        return ((z_alpha * std_null + z_beta * std_alt) / abs(diff)) ** 2
    s_null = std_null / math.sqrt(p["nobs1"])
    s_alt = std_alt / math.sqrt(p["nobs1"])
    if alt == "two-sided":
        crit = _z(1.0 - alpha / 2.0) * s_null
        return _phi((-crit - diff) / s_alt) + (1.0 - _phi((crit - diff) / s_alt))
    if alt == "larger":
        crit = _z(1.0 - alpha) * s_null
        return 1.0 - _phi((crit - diff) / s_alt)
    crit = _z(alpha) * s_null
    return _phi((crit - diff) / s_alt)


def same(a, b):
    # stdlib math.erf underflows extreme tails below ~1e-16 where scipy.stats.norm.sf
    # remains accurate, and bisection on erf has ~1e-13 tail noise.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-11)
