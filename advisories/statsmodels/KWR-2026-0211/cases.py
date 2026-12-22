"""Wald Poisson TOST returns min, rather than max, of its one-sided p-values."""
import math


def cases():
    return [
        ("upper-margin test dominates", True,
         {"count1": 60, "n1": 100.0, "count2": 30, "n2": 100.0,
          "low": 1.0, "upp": 3.0}),
        ("lower-margin test dominates", True,
         {"count1": 60, "n1": 100.0, "count2": 30, "n2": 100.0,
          "low": 1.5, "upp": 3.0}),
        ("unequal exposures, upper-margin test dominates", True,
         {"count1": 40, "n1": 80.0, "count2": 20, "n2": 100.0,
          "low": 1.25, "upp": 4.0}),

        # Near misses: each has the same data and lower margin as a trigger,
        # but its upper margin makes z(low) = -z(upp). The one-sided p-values
        # therefore coincide, so min and max give the same correct answer.
        ("balanced Wald margins", False,
         {"count1": 60, "n1": 100.0, "count2": 30, "n2": 100.0,
          "low": 1.0, "upp": 5.0}),
        ("balanced Wald margins, second lower margin", False,
         {"count1": 60, "n1": 100.0, "count2": 30, "n2": 100.0,
          "low": 1.5, "upp": 2.75}),
        ("balanced Wald margins with unequal exposures", False,
         {"count1": 40, "n1": 80.0, "count2": 20, "n2": 100.0,
          "low": 1.25, "upp": 6.25}),
    ]


def observed(p):
    from statsmodels.stats.rates import tost_poisson_2indep
    res = tost_poisson_2indep(
        p["count1"], p["n1"], p["count2"], p["n2"],
        p["low"], p["upp"], method="wald"
    )
    return float(res.pvalue)


def expected(p):
    # For H0: rate1 / rate2 = m, the Wald test uses the plug-in statistic
    # z(m) = (rate1 - m*rate2) / sqrt(rate1/n1 + m**2*rate2/n2).
    rate1 = p["count1"] / p["n1"]
    rate2 = p["count2"] / p["n2"]

    def z(m):
        variance = rate1 / p["n1"] + m ** 2 * rate2 / p["n2"]
        return (rate1 - m * rate2) / math.sqrt(variance)

    root2 = math.sqrt(2.0)
    # At the lower margin the alternative is "larger" (normal upper tail);
    # at the upper margin it is "smaller" (normal lower tail).
    p_low = 0.5 * math.erfc(z(p["low"]) / root2)
    p_upp = 0.5 * math.erfc(-z(p["upp"]) / root2)

    # TOST rule: "the p-value is the maximum of the two one-sided p-values";
    # both one-sided non-equivalence nulls must be rejected.
    return max(p_low, p_upp)
