"""tost_poisson_2indep and tost_proportions_2indep return min instead of max of their one-sided p-values."""
import math


def cases():
    return [
        ("poisson wald, asymmetric margins", True,
         {"fn": "poisson", "method": "wald", "count1": 60, "n1": 100.0, "count2": 30, "n2": 100.0,
          "low": 1.0, "upp": 3.0}),
        ("poisson score, asymmetric margins", True,
         {"fn": "poisson", "method": "score", "count1": 60, "n1": 100.0, "count2": 30, "n2": 100.0,
          "low": 1.0, "upp": 3.0}),
        ("proportions wald, asymmetric margins", True,
         {"fn": "proportions", "method": "wald", "count1": 20, "n1": 50, "count2": 10, "n2": 50,
          "low": 0.0, "upp": 0.5}),
        ("poisson wald, balanced margins", False,
         {"fn": "poisson", "method": "wald", "count1": 60, "n1": 100.0, "count2": 30, "n2": 100.0,
          "low": 1.0, "upp": 5.0}),
        ("poisson wald, balanced unequal exposures", False,
         {"fn": "poisson", "method": "wald", "count1": 40, "n1": 80.0, "count2": 20, "n2": 100.0,
          "low": 1.25, "upp": 6.25}),
        ("proportions wald, balanced margins", False,
         {"fn": "proportions", "method": "wald", "count1": 20, "n1": 50, "count2": 10, "n2": 50,
          "low": 0.0, "upp": 0.4}),
    ]


def observed(p):
    from statsmodels.stats.proportion import tost_proportions_2indep
    from statsmodels.stats.rates import tost_poisson_2indep
    if p["fn"] == "poisson":
        res = tost_poisson_2indep(
            p["count1"], p["n1"], p["count2"], p["n2"], p["low"], p["upp"], method=p["method"])
    else:
        res = tost_proportions_2indep(
            p["count1"], p["n1"], p["count2"], p["n2"], p["low"], p["upp"],
            method=p["method"], compare="diff")
    return float(res.pvalue)


def _z_poisson(p, m):
    r1 = p["count1"] / p["n1"]
    r2 = p["count2"] / p["n2"]
    if p["method"] == "wald":
        var = r1 / p["n1"] + (m ** 2) * r2 / p["n2"]
    else:
        r2_hat = (p["count1"] + p["count2"]) / (m * p["n1"] + p["n2"])
        r1_hat = m * r2_hat
        var = r1_hat / p["n1"] + (m ** 2) * r2_hat / p["n2"]
    return (r1 - m * r2) / math.sqrt(var)


def _z_prop_wald(p, m):
    p1 = p["count1"] / p["n1"]
    p2 = p["count2"] / p["n2"]
    var = p1 * (1.0 - p1) / p["n1"] + p2 * (1.0 - p2) / p["n2"]
    return ((p1 - p2) - m) / math.sqrt(var)


def expected(p):
    root2 = math.sqrt(2.0)
    if p["fn"] == "poisson":
        z_low = _z_poisson(p, p["low"])
        z_upp = _z_poisson(p, p["upp"])
    else:
        z_low = _z_prop_wald(p, p["low"])
        z_upp = _z_prop_wald(p, p["upp"])
    p_low = 0.5 * math.erfc(z_low / root2)
    p_upp = 0.5 * math.erfc(-z_upp / root2)
    return max(p_low, p_upp)
