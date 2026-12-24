import random


def sample(rng: random.Random):
    fn = rng.choice(["fdtri", "ppf", "isf"])
    tail = rng.choice(["upper", "upper", "upper", "lower"])
    small_df = rng.choice([0.5, 1, 2])
    large_df = rng.choice([10000, 20000, 30000, 50000, 100000])
    if tail == "upper":
        dfn, dfd = small_df, large_df
        q = rng.choice([1e-4, 1e-5, 1e-6, 5e-7, 2e-7, 1e-7, 5e-8, 1e-8, 1e-9, 1e-10])
        p = 1.0 - q
    else:
        dfn, dfd = large_df, small_df
        q = rng.choice([1e-4, 1e-5, 1e-6, 5e-7, 2e-7, 1e-7, 5e-8, 1e-8, 1e-9, 1e-10])
        p = q
    return {"dfn": dfn, "dfd": dfd, "p": p, "func": fn}


def applies(p):
    dfn, dfd, prob = p["dfn"], p["dfd"], p["p"]
    upper = dfn <= 2 and dfd >= 30000 and (1.0 - prob) <= 5e-7
    lower = dfd <= 2 and dfn >= 1000 and prob <= 5e-7
    return upper or lower


def workaround(p):
    from scipy.optimize import brentq
    from scipy.stats import f

    dfn, dfd, prob = float(p["dfn"]), float(p["dfd"]), float(p["p"])
    if prob > 0.5:
        target = 1.0 - prob
        lo, hi = 0.0, 1.0
        while float(f.sf(hi, dfn, dfd)) > target:
            hi *= 2.0
        return float(brentq(lambda x: float(f.sf(x, dfn, dfd)) - target, lo, hi, rtol=1e-12))
    target = prob
    hi = 1.0
    while float(f.cdf(hi, dfn, dfd)) < target:
        hi *= 2.0
    return float(brentq(lambda x: float(f.cdf(x, dfn, dfd)) - target, 0.0, hi, rtol=1e-12))
