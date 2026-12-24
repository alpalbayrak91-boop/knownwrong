import math
import random


def sample(rng: random.Random):
    regime = rng.choice(["tiny_q", "near_cut", "safe_q", "true_is_n"])
    if regime == "tiny_q":
        q = 10.0 ** rng.uniform(-35, -17)
        n = rng.choice([50, 100, 500, 1000, 5000, 10000, 20000])
        p = rng.choice([1e-5, 4e-5, 1e-4, 0.004, 0.01, 0.1, 0.5])
    elif regime == "near_cut":
        cut = 2.0 ** -54
        if rng.random() < 0.5:
            q = cut * rng.uniform(0.1, 1.0)
        else:
            q = max(math.nextafter(cut, 1.0), cut * rng.uniform(1.01, 5.0))
        n = rng.choice([100, 1000, 5000, 10000])
        p = rng.choice([4e-5, 1e-4, 0.01, 0.1, 0.5])
    elif regime == "safe_q":
        q = 10.0 ** rng.uniform(-15, -1)
        n = rng.choice([50, 100, 500, 1000, 5000, 10000])
        p = rng.choice([4e-5, 1e-4, 0.01, 0.1, 0.5, 0.9])
    else:
        q = 10.0 ** rng.uniform(-30, -17)
        n = rng.choice([10, 20, 50, 100])
        p = rng.choice([0.95, 0.98, 0.99])
    return {"q": q, "n": n, "p": p}


def applies(p):
    q, n, prob = p["q"], p["n"], p["p"]
    if not (0.0 < prob < 1.0 and 0.0 < q <= 2.0 ** -54):
        return False
    return n * math.log(prob) <= math.log(q)


def workaround(p):
    from scipy.stats import binom
    q, n, prob = p["q"], p["n"], p["p"]
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if binom.sf(mid, n, prob) <= q:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)
