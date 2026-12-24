import random


def sample(rng: random.Random):
    func = rng.choice(["fdtri", "f.ppf", "f.isf"])
    dfd = rng.choice([10000, 15000, 20000, 24000, 30000, 50000, 100000])
    q = rng.choice([1e-9, 1e-8, 5e-8, 1e-7, 5e-7, 9e-7, 1e-6, 1e-4, 1e-2])
    return {"func": func, "dfn": 1, "dfd": dfd, "q": q}


def applies(p):
    return p["dfn"] == 1 and p["dfd"] >= 24000 and p["q"] <= 9e-7


def workaround(p):
    from scipy.optimize import brentq
    from scipy.stats import f as f_dist

    dfn, dfd, q = p["dfn"], p["dfd"], p["q"]
    hi = 1.0
    while f_dist.sf(hi, dfn, dfd) > q:
        hi *= 2.0
    return float(brentq(lambda x: f_dist.sf(x, dfn, dfd) - q, 0.0, hi, xtol=1e-12, rtol=1e-12))
