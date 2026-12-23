"""Unequal-size equivalence power in statsmodels.stats.rates (issue #10519).

The affected Poisson function uses nobs2 where its per-nobs1 variances require
nobs1 and has an incorrect score-null variance. The negative-binomial function
swaps rate1 and rate2 in its alternative variance. The score cases below are
Poisson; the negative-binomial cases isolate the rate swap with method_var='alt'.
"""
import math
from statistics import NormalDist


def cases():
    return [
        ("poisson alt, ratio 2", True,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200,
          "nobs_ratio": 2.0, "low": 0.8, "upp": 1.25, "method_var": "alt"}),
        ("poisson alt, ratio 1/2", True,
         {"kind": "poisson", "rate1": 2.0, "rate2": 2.0, "nobs1": 200,
          "nobs_ratio": 0.5, "low": 0.8, "upp": 1.25, "method_var": "alt"}),
        ("poisson score, ratio 2", True,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200,
          "nobs_ratio": 2.0, "low": 0.8, "upp": 1.25, "method_var": "score"}),
        ("neginb alt, ratio 4 and unequal rates", True,
         {"kind": "neginb", "rate1": 1.2, "rate2": 1.0, "nobs1": 200,
          "nobs_ratio": 4.0, "low": 0.8, "upp": 1.25, "method_var": "alt",
          "dispersion": 0.1}),
        ("poisson alt, equal group sizes", False,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200,
          "nobs_ratio": 1.0, "low": 0.8, "upp": 1.25, "method_var": "alt"}),
        ("poisson score, equal group sizes", False,
         {"kind": "poisson", "rate1": 1.0, "rate2": 1.0, "nobs1": 200,
          "nobs_ratio": 1.0, "low": 0.8, "upp": 1.25, "method_var": "score"}),
        ("neginb alt, equal rates remove the swap", False,
         {"kind": "neginb", "rate1": 1.0, "rate2": 1.0, "nobs1": 200,
          "nobs_ratio": 4.0, "low": 0.8, "upp": 1.25, "method_var": "alt",
          "dispersion": 0.1}),
        ("neginb alt, equal group sizes but unequal rates", False,
         {"kind": "neginb", "rate1": 1.2, "rate2": 1.0, "nobs1": 200,
          "nobs_ratio": 1.0, "low": 0.8, "upp": 1.25, "method_var": "alt",
          "dispersion": 0.1}),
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
            method_var=p["method_var"], alpha=0.05))
    return float(power_equivalence_neginb_2indep(
        rate1=p["rate1"], rate2=p["rate2"], nobs1=p["nobs1"],
        low=p["low"], upp=p["upp"], nobs_ratio=p["nobs_ratio"],
        method_var=p["method_var"], dispersion=p["dispersion"], alpha=0.05))


def expected(p):
    # The delta-method variance of log(rate1/rate2), per nobs1, is
    #   [1/rate1 + 1/(nobs_ratio*rate2)] / nobs1
    # for Poisson counts. Negative-binomial counts add
    #   dispersion * (1 + 1/nobs_ratio) / nobs1.
    # With method_var='alt', the null variance used by the TOST calculation is
    # the same alternative variance.
    r1, r2 = p["rate1"], p["rate2"]
    n1, ratio = p["nobs1"], p["nobs_ratio"]
    low, upp = p["low"], p["upp"]
    v1 = 1.0 / r1 + 1.0 / (ratio * r2)
    if p["kind"] == "neginb":
        v1 += p["dispersion"] * (1.0 + 1.0 / ratio)

    if p["method_var"] == "alt":
        v0_low = v0_upp = v1
    else:
        # For the Poisson score cases, constrained CMLE under rate1/rate2=m
        # gives the per-nobs1 null variance numerator
        #   (m + nobs_ratio)**2 /
        #       (m * nobs_ratio * (rate1 + nobs_ratio*rate2)).
        # This is the same constrained-null rule used by
        # power_poisson_ratio_2indep, not (1 + m*nobs_ratio)**2.
        def null_var(m):
            return (m + ratio) ** 2 / (m * ratio * (r1 + ratio * r2))

        v0_low = null_var(low)
        v0_upp = null_var(upp)

    # TOST rejects precisely when the estimated log ratio is above
    # log(low) + z*se0_low and below log(upp) - z*se0_upp. Under the
    # alternative the estimate is normal with mean log(rate1/rate2) and
    # standard deviation sqrt(v1/n1), giving the two-CDF difference below.
    nd = NormalDist()
    z = nd.inv_cdf(0.95)
    lower = math.log(low) + z * math.sqrt(v0_low / n1)
    upper = math.log(upp) - z * math.sqrt(v0_upp / n1)
    mean = math.log(r1 / r2)
    sd = math.sqrt(v1 / n1)
    return nd.cdf((upper - mean) / sd) - nd.cdf((lower - mean) / sd)
