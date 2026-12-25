import math
import random


def sample(rng: random.Random):
    mode = rng.randrange(5)
    if mode == 0:
        n = rng.choice([50, 200, 500, 1000, 5000, 10000])
        p = 10.0 ** rng.uniform(-5.0, -0.3)
        q = 10.0 ** rng.uniform(-120.0, -16.3)
        return {"q": q, "n": n, "p": p}
    if mode == 1:
        n = rng.randint(200, 1500)
        p = rng.uniform(0.05, 0.55)
        q = 10.0 ** rng.uniform(-305.0, -220.0)
        return {"q": q, "n": n, "p": p}
    if mode == 2:
        n = rng.randint(5, 80)
        p = rng.uniform(0.82, 0.995)
        q = 10.0 ** rng.uniform(-30.0, -16.3)
        return {"q": q, "n": n, "p": p}
    if mode == 3:
        n = rng.choice([500, 1000, 5000, 10000])
        p = rng.choice([4e-5, 1e-4, 1e-3, 0.01, 0.1])
        q = rng.choice([1e-18, 5e-17, 2.0**-54, 2e-16, 1e-15, 1e-12])
        return {"q": q, "n": n, "p": p}
    n = rng.choice([20, 100, 500, 2000, 10000])
    p = 10.0 ** rng.uniform(-4.0, -0.2)
    q = 10.0 ** rng.uniform(-13.5, -0.2)
    return {"q": q, "n": n, "p": p}


def applies(p):
    q, n, prob = p["q"], p["n"], p["p"]
    if q <= 0.0 or prob <= 0.0 or prob >= 1.0:
        return False
    return (1.0 - q == 1.0) and (n * math.log(prob) <= math.log(q))


def workaround(p):
    import numpy as np
    from scipy.special import logsumexp
    from scipy.stats import binom

    q, n, prob = p["q"], p["n"], p["p"]
    if q <= 0.0:
        return int(n)
    if prob <= 0.0:
        return 0
    if prob >= 1.0:
        return int(n) if q < 1.0 else 0
    log_q = math.log(q)
    ks = np.arange(n + 1)
    lpmf = binom.logpmf(ks, n, prob)
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        log_sf = float(logsumexp(lpmf[mid + 1:])) if mid < n else -math.inf
        if log_sf <= log_q:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)
