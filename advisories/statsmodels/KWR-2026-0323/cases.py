"""Unequal-size equivalence power in statsmodels.stats.rates (issue #10519).

power_equivalence_poisson_2indep passes nobs2 instead of nobs1 and uses the wrong
score-null variance numerator (1 + m*nobs_ratio)**2 instead of (m + nobs_ratio)**2.
power_equivalence_neginb_2indep swaps rate1 and rate2 in its alternative variance v1.
"""
import math
from statistics import NormalDist


def cases():
    return [
        ("poisson alt, ratio 2", True,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200, "nobs_ratio": 2.0,
          "low": 0.8, "upp": 1.25, "method_var": "alt", "exposure": 1.0, "dispersion": 1.0, "alpha": 0.05}),
        ("poisson alt, ratio 1/2", True,
         {"kind": "poisson", "rate1": 2.0, "rate2": 2.0, "nobs1": 200, "nobs_ratio": 0.5,
          "low": 0.8, "upp": 1.25, "method_var": "alt", "exposure": 1.0, "dispersion": 1.0, "alpha": 0.05}),
        ("poisson score, ratio 2", True,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200, "nobs_ratio": 2.0,
          "low": 0.8, "upp": 1.25, "method_var": "score", "exposure": 1.0, "dispersion": 1.0, "alpha": 0.05}),
        ("neginb alt, ratio 4 and unequal rates", True,
         {"kind": "neginb", "rate1": 1.2, "rate2": 1.0, "nobs1": 200, "nobs_ratio": 4.0,
          "low": 0.8, "upp": 1.25, "method_var": "alt", "exposure": 1.0, "dispersion": 0.1, "alpha": 0.05}),
        ("poisson alt, equal group sizes", False,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200, "nobs_ratio": 1.0,
          "low": 0.8, "upp": 1.25, "method_var": "alt", "exposure": 1.0, "dispersion": 1.0, "alpha": 0.05}),
        ("poisson score, equal group sizes", False,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200, "nobs_ratio": 1.0,
          "low": 0.8, "upp": 1.25, "method_var": "score", "exposure": 1.0, "dispersion": 1.0, "alpha": 0.05}),
        ("neginb alt, equal rates remove the swap", False,
         {"kind": "neginb", "rate1": 1.0, "rate2": 1.0, "nobs1": 200, "nobs_ratio": 4.0,
          "low": 0.8, "upp": 1.25, "method_var": "alt", "exposure": 1.0, "dispersion": 0.1, "alpha": 0.05}),
        ("neginb alt, equal group sizes but unequal rates", False,
         {"kind": "neginb", "rate1": 1.2, "rate2": 1.0, "nobs1": 200, "nobs_ratio": 1.0,
          "low": 0.8, "upp": 1.25, "method_var": "alt", "exposure": 1.0, "dispersion": 0.1, "alpha": 0.05}),
    ]


def observed(p):
    from statsmodels.stats.rates import (
        power_equivalence_neginb_2indep,
        power_equivalence_poisson_2indep,
    )
    if p["kind"] == "poisson":
        return float(power_equivalence_poisson_2indep(
            rate1=p["rate1"], rate2=p["rate2"], nobs1=p["nobs1"],
            low=p["low"], upp=p["upp"], nobs_ratio=p["nobs_ratio"],
            exposure=p["exposure"], dispersion=p["dispersion"],
            method_var=p["method_var"], alpha=p["alpha"]))
    return float(power_equivalence_neginb_2indep(
        rate1=p["rate1"], rate2=p["rate2"], nobs1=p["nobs1"],
        low=p["low"], upp=p["upp"], nobs_ratio=p["nobs_ratio"],
        exposure=p["exposure"], dispersion=p["dispersion"],
        method_var=p["method_var"], alpha=p["alpha"]))


def expected(p):
    r1, r2 = p["rate1"], p["rate2"]
    n1, ratio = p["nobs1"], p["nobs_ratio"]
    low, upp = p["low"], p["upp"]
    exp_, disp, alpha = p["exposure"], p["dispersion"], p["alpha"]
    if p["kind"] == "poisson":
        v1 = disp / exp_ * (1.0 / r1 + 1.0 / (ratio * r2))
    else:
        v1 = (1.0 / r1 + 1.0 / (ratio * r2)) / exp_ + disp * (1.0 + 1.0 / ratio)

    if p["method_var"] == "alt":
        v0_low = v0_upp = v1
    else:
        def null_var(m):
            return disp / exp_ * (m + ratio) ** 2 / (m * ratio * (r1 + ratio * r2))
        v0_low = null_var(low)
        v0_upp = null_var(upp)

    nd = NormalDist()
    z = nd.inv_cdf(1.0 - alpha)
    lower = math.log(low) + z * math.sqrt(v0_low / n1)
    upper = math.log(upp) - z * math.sqrt(v0_upp / n1)
    mean = math.log(r1 / r2)
    sd = math.sqrt(v1 / n1)
    # _power_equivalence_het returns unclipped 1 - (p1 + p2)
    return nd.cdf((upper - mean) / sd) - nd.cdf((lower - mean) / sd)


def same(a, b):
    # NormalDist().cdf vs scipy.stats.norm.sf can differ by ~1e-33 when both tails underflow near 0.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-11)
