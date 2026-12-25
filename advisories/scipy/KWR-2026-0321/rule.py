import random


def sample(rng: random.Random):
    func = rng.choice(["fdtri", "f.ppf", "f.isf"])
    mode = rng.randrange(6)

    if mode == 0:
        dfn = rng.choice([0.5, 1.0, 1.5, 2.0, rng.uniform(0.3, 2.0)])
        dfd = rng.randint(23400, 180000)
        q = 10.0 ** rng.uniform(-10.0, -6.02)
        return {"func": func, "dfn": dfn, "dfd": dfd, "q": q}
    if mode == 1:
        dfn = rng.choice([0.5, 1.0, 2.0])
        dfd = rng.randint(22000, 24500)
        q = 10.0 ** rng.uniform(-9.0, -5.5)
        return {"func": func, "dfn": dfn, "dfd": dfd, "q": q}
    if mode == 2:
        dfn = rng.choice([3, 5, 8, 10, 15, 20, 30, 50])
        dfd = rng.randint(30000, 200000)
        q = 10.0 ** rng.uniform(-10.0, -5.2)
        return {"func": func, "dfn": dfn, "dfd": dfd, "q": q}
    if mode == 3:
        dfd = rng.randint(200000, 800000)
        q = 10.0 ** rng.uniform(-8.0, -5.0)
        return {"func": func, "dfn": 1.0, "dfd": dfd, "q": q}
    if mode == 4:
        dfn = rng.choice([0.5, 1, 2, 5, 10, 25])
        dfd = rng.randint(20, 20000)
        q = 10.0 ** rng.uniform(-8.5, -0.3)
        return {"func": func, "dfn": dfn, "dfd": dfd, "q": q}
    dfn = rng.choice([1, 2, 10, 30])
    dfd = rng.randint(25000, 150000)
    q = 10.0 ** rng.uniform(-4.5, -0.3)
    return {"func": func, "dfn": dfn, "dfd": dfd, "q": q}


def applies(p):
    dfn, dfd, q = float(p["dfn"]), float(p["dfd"]), float(p["q"])
    if dfd < 23180.0:
        return False
    if dfn <= 2.0:
        return q < 1e-6
    return dfd >= 25000.0 and q < 1e-5


def workaround(p):
    from scipy.optimize import brentq
    from scipy.stats import f as f_dist

    dfn, dfd, q = p["dfn"], p["dfd"], p["q"]
    hi = 1.0
    while f_dist.sf(hi, dfn, dfd) > q:
        hi *= 2.0
    return float(brentq(lambda x: f_dist.sf(x, dfn, dfd) - q, 0.0, hi, xtol=1e-12, rtol=1e-12))
