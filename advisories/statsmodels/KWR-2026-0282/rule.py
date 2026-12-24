import random


def sample(rng: random.Random):
    n1 = rng.randint(5, 25)
    n2 = rng.randint(5, 25)
    mode = rng.choice(["c2_full", "both_full", "interior", "interior"])
    if mode == "c2_full":
        c1 = rng.randint(1, n1 - 1)
        c2 = n2
    elif mode == "both_full":
        c1 = n1
        c2 = n2
    else:
        c1 = rng.randint(1, n1 - 1)
        c2 = rng.randint(1, n2 - 1)
    alpha = rng.choice([0.01, 0.05, 0.05, 0.10, 0.20])
    correction = rng.choice([True, True, False])
    return {"c1": c1, "n1": n1, "c2": c2, "n2": n2, "alpha": alpha, "correction": correction}


def applies(p):
    return p["c1"] > 0 and p["c2"] == p["n2"]


def workaround(p):
    import numpy as np
    from scipy import optimize, stats
    from statsmodels.stats.proportion import score_test_proportions_2indep

    c1, n1, c2, n2 = p["c1"], p["n1"], p["c2"], p["n2"]
    alpha = p.get("alpha", 0.05)
    correction = p.get("correction", True)
    if c1 == n1 and c2 == n2:
        z2 = float(stats.norm.isf(alpha / 2.0) ** 2)
        if correction:
            z2 *= (n1 + n2) / (n1 + n2 - 1.0)
        return [float(n1 / (n1 + z2)), float(1.0 + z2 / n2)]

    def func(log_ratio):
        res = score_test_proportions_2indep(
            c1, n1, c2, n2,
            value=float(np.exp(log_ratio)),
            compare="ratio",
            correction=correction,
        )
        return float(res.pvalue) - alpha

    log_inside = float(np.log((c1 / n1) / (c2 / n2)))
    lo = log_inside - 1.0
    step = 1.0
    while func(lo) > 0.0:
        lo -= step
        step *= 2.0
    low = float(np.exp(optimize.brentq(func, lo, log_inside)))

    hi = log_inside + 1.0
    step = 1.0
    while func(hi) > 0.0:
        hi += step
        step *= 2.0
    upp = float(np.exp(optimize.brentq(func, log_inside, hi)))
    return [low, upp]
