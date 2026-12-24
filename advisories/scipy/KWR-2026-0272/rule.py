import math
import random


def sample(rng: random.Random):
    regime = rng.choice(["tiny_q", "near_boundary", "normal_q", "true_n"])
    if regime == "true_n":
        n = rng.randint(5, 100)
        p = rng.uniform(0.85, 0.995)
        q = 10.0 ** rng.uniform(-35, -18)
    elif regime == "tiny_q":
        n = rng.choice([100, 500, 1000, 5000, 10000, 20000])
        p = 10.0 ** rng.uniform(-5, -1)
        q = 10.0 ** rng.uniform(-35, -17)
    elif regime == "near_boundary":
        n = rng.choice([500, 1000, 5000, 10000])
        p = rng.choice([4e-5, 1e-4, 1e-3, 0.01, 0.1])
        q = rng.choice([1e-18, 5e-17, 2.0**-54, 1e-16, 2e-16, 1e-15, 1e-12])
    else:
        n = rng.choice([50, 200, 1000, 10000])
        p = 10.0 ** rng.uniform(-4, -0.5)
        q = 10.0 ** rng.uniform(-14, -1)
    return {"q": q, "n": n, "p": p}


def applies(p):
    q, n, prob = p["q"], p["n"], p["p"]
    return q > 0.0 and (1.0 - q == 1.0) and (n * math.log(prob) <= math.log(q))


def workaround(p):
    from scipy.stats import binom

    q, n, prob = p["q"], p["n"], p["p"]
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if float(binom.sf(mid, n, prob)) <= q:
            hi = mid
        else:
            lo = mid + 1
    return lo
