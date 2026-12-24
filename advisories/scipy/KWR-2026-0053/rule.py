import random


def sample(rng: random.Random):
    func = rng.choice(["mean", "stats", "moment"])
    regime = rng.choice(["overflow", "near_boundary", "small"])
    if regime == "overflow":
        n = rng.randint(65536, 500000)
        N = rng.randint(65536, 500000)
        M = max(n, N) + rng.randint(0, 200000)
    elif regime == "near_boundary":
        n = rng.choice([65534, 65535, 65536, 65537, 100000, 370000])
        N = rng.choice([65534, 65535, 65536, 65537, 42949, 42950, 12000])
        M = max(n, N) + rng.randint(1000, 100000)
    else:
        M = rng.randint(20, 50000)
        n = rng.randint(1, M)
        N = rng.randint(1, M)
    return {"func": func, "M": M, "n": n, "N": N}


def applies(p):
    return p["n"] * p["N"] >= 2**32


def workaround(p):
    return float(p["n"] / p["M"] * p["N"])
