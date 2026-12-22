"""MNLogit wald_test combines C-raveled params with F-raveled covariance.

The grouped count data below have a closed-form maximum-likelihood fit, so the
correct statistic can be computed without fitting a second model.
"""
import math


def cases():
    counts = [[40, 30, 20], [20, 50, 30], [30, 10, 60]]
    return [
        ("group 1 dummy, equation 0", True,
         {"design": "full", "counts": counts,
          "row": [0, 1, 0, 0, 0, 0]}),
        ("group 2 dummy, equation 0", True,
         {"design": "full", "counts": counts,
          "row": [0, 0, 1, 0, 0, 0]}),
        ("intercept, equation 1", True,
         {"design": "full", "counts": counts,
          "row": [0, 0, 0, 1, 0, 0]}),
        ("near miss: coefficient 0 has the same C/F position", False,
         {"design": "full", "counts": counts,
          "row": [1, 0, 0, 0, 0, 0]}),
        ("near miss: two outcomes make C/F orders identical", False,
         {"design": "full", "counts": [[40, 30], [20, 50], [30, 10]],
          "row": [0, 0, 1]}),
        ("near miss: one explanatory column makes C/F orders identical", False,
         {"design": "intercept", "counts": counts, "row": [0, 1]}),
    ]


def observed(p):
    import statsmodels.api as sm

    y, x = [], []
    for g, cell in enumerate(p["counts"]):
        if p["design"] == "full":
            # Intercept plus one dummy for each nonbaseline group.
            xrow = [1.0] + [float(g == h)
                            for h in range(1, len(p["counts"]))]
        else:
            xrow = [1.0]
        for outcome, n in enumerate(cell):
            y.extend([outcome] * n)
            x.extend([xrow] * n)

    res = sm.MNLogit(y, x).fit(method="newton", maxiter=100,
                               tol=1e-12, disp=0)
    test = res.wald_test([p["row"]], use_f=False, scalar=True)
    return float(test.statistic)


def expected(p):
    counts = p["counts"]
    if p["design"] == "intercept":
        counts = [[sum(group[y] for group in counts)
                   for y in range(len(counts[0]))]]
    k = len(counts)

    # The public layout is "raveled by columns ('F' order), i.e stacked by
    # equation". Thus a one-hot contrast index j decodes as follows.
    j = p["row"].index(1)
    equation, group = divmod(j, k)

    # With an intercept and group dummies, each group's fitted probabilities
    # are its observed count proportions. A baseline coefficient is therefore
    # log(c_e / c_0), and a dummy is the difference of two such independent
    # group estimates. The inverse-Hessian variance of log(c_e / c_0) is
    # 1/c_e + 1/c_0. For one selected coefficient, the documented Wald
    # quadratic form (R b)' (R V R')^-1 (R b) reduces to b**2 / var(b).
    baseline = math.log(counts[0][equation + 1] / counts[0][0])
    variance = (1.0 / counts[0][0]
                + 1.0 / counts[0][equation + 1])
    if group == 0:
        beta = baseline
    else:
        beta = math.log(counts[group][equation + 1]
                        / counts[group][0]) - baseline
        variance += (1.0 / counts[group][0]
                     + 1.0 / counts[group][equation + 1])
    return beta * beta / variance
