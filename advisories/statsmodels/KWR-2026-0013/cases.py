"""statsmodels samplesize for two proportions ignores the sample size ratio in the null std."""
import math


def cases():
    return [
        ("samplesize, ratio 2", True, {"p1": 0.2, "p2": 0.1, "ratio": 2.0, "power": 0.8, "alpha": 0.05}),
        ("samplesize, ratio 0.5", True, {"p1": 0.2, "p2": 0.1, "ratio": 0.5, "power": 0.8, "alpha": 0.05}),
        ("samplesize, ratio 3", True, {"p1": 0.35, "p2": 0.2, "ratio": 3.0, "power": 0.8, "alpha": 0.05}),
        ("samplesize, ratio 1", False, {"p1": 0.2, "p2": 0.1, "ratio": 1.0, "power": 0.8, "alpha": 0.05}),
        ("samplesize, ratio 1 other diff", False, {"p1": 0.35, "p2": 0.2, "ratio": 1.0, "power": 0.8, "alpha": 0.05}),
        ("samplesize, ratio 1 power 0.9", False, {"p1": 0.2, "p2": 0.1, "ratio": 1.0, "power": 0.9, "alpha": 0.05}),
    ]


def _z(p):
    # inverse normal CDF by bisection on math.erf (standard library only)
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _nobs1(p1, p2, ratio, power, alpha):
    # Fleiss, Tytun & Ury (1980) normal approximation, as documented in statsmodels:
    #   p_pooled = (p1 + ratio*p2) / (1 + ratio)
    #   std_null = sqrt(p_pooled*(1-p_pooled)*(1 + 1/ratio))   <- uses the ratio
    #   std_alt  = sqrt(p1*(1-p1) + p2*(1-p2)/ratio)
    #   nobs1 = ((z_{1-alpha/2}*std_null + z_power*std_alt) / |p1-p2|)**2
    p_pooled = (p1 + ratio * p2) / (1.0 + ratio)
    std_null = math.sqrt(p_pooled * (1 - p_pooled) * (1 + 1.0 / ratio))
    std_alt = math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)
    z_alpha = _z(1 - alpha / 2.0)
    z_beta = _z(power)
    return ((z_alpha * std_null + z_beta * std_alt) / abs(p1 - p2)) ** 2


def observed(p):
    from statsmodels.stats.proportion import samplesize_proportions_2indep_onetail
    return float(samplesize_proportions_2indep_onetail(
        p["p1"] - p["p2"], p["p2"], power=p["power"], ratio=p["ratio"], alpha=p["alpha"]))


def expected(p):
    return _nobs1(p["p1"], p["p2"], p["ratio"], p["power"], p["alpha"])
