"""Wrong Miettinen-Nurminen constrained MLE for nonzero risk differences.

The cubic's linear coefficient uses count0 where nobs0 belongs.  For an
interior restricted MLE, the returned root is therefore wrong when d != 0
and x0 < n0.  Here x0/n0 are statsmodels' count2/nobs2, and prop2_null is p0.
"""


def cases():
    return [
        ("diff 0.2, 7/34 vs 1/34", True,
         {"x1": 7, "n1": 34, "x0": 1, "n0": 34, "d": 0.2}),
        ("diff -0.2, 2/30 vs 3/30", True,
         {"x1": 2, "n1": 30, "x0": 3, "n0": 30, "d": -0.2}),
        ("diff 0.1, 12/50 vs 5/50", True,
         {"x1": 12, "n1": 50, "x0": 5, "n0": 50, "d": 0.1}),
        ("diff equals the observed difference", True,
         {"x1": 20, "n1": 80, "x0": 8, "n0": 80, "d": 0.15}),
        ("zero diff uses the pooled shortcut", False,
         {"x1": 7, "n1": 34, "x0": 1, "n0": 34, "d": 0.0}),
        ("zero diff, 2/30 vs 3/30", False,
         {"x1": 2, "n1": 30, "x0": 3, "n0": 30, "d": 0.0}),
        ("nonzero diff but no failures in group 0", False,
         {"x1": 7, "n1": 34, "x0": 34, "n0": 34, "d": 0.2}),
    ]


def score(p0, x1, n1, x0, n0, d):
    return (x1 / (p0 + d) - (n1 - x1) / (1 - p0 - d)
            + x0 / p0 - (n0 - x0) / (1 - p0))


def expected(p):
    # The documented rule is that "the constrained MLE solves" the score equation
    #   x1/(p0+d) - (n1-x1)/(1-p0-d) + x0/p0 - (n0-x0)/(1-p0) = 0.
    # This is the derivative of the restricted binomial log-likelihood.  The
    # score is strictly decreasing, so bisection finds its unique interior root.
    x1, n1, x0, n0, d = p["x1"], p["n1"], p["x0"], p["n0"], p["d"]
    if d == 0:
        # With a common success probability, the binomial MLE is the pooled
        # success fraction.
        return (x1 + x0) / (n1 + n0)

    # Both p0 and p1 = p0 + d must lie between zero and one.
    lo = max(0.0, -d)
    hi = min(1.0, 1.0 - d)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if score(mid, x1, n1, x0, n0, d) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def observed(p):
    from statsmodels.stats.proportion import score_test_proportions_2indep
    result = score_test_proportions_2indep(
        p["x1"], p["n1"], p["x0"], p["n0"],
        value=p["d"], compare="diff")
    return float(result.prop2_null)
