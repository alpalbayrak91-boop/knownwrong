import random

U32_LIMIT = 2 ** 32


def sample(rng: random.Random):
    fn = rng.choice(["mean", "mean", "stats", "var"])
    regime = rng.choice(["small", "near_below", "near_above", "large_prod", "large_M", "zero"])
    if regime == "small":
        M = rng.randint(20, 50000)
        n = rng.randint(1, M - 1)
        N = rng.randint(1, M - 1)
    elif regime == "near_below":
        n = rng.randint(60000, 65535)
        N = rng.randint(60000, min(65535, (U32_LIMIT - 1) // n))
        M = max(n, N) + rng.randint(1, 50000)
    elif regime == "near_above":
        n = rng.randint(65536, 100000)
        N = rng.randint(65536, 100000)
        M = max(n, N) + rng.randint(1, 50000)
    elif regime == "large_prod":
        M = rng.randint(200000, 2000000)
        n = rng.randint(100000, M - 1)
        N = rng.randint(50000, M - 1)
        if n * N < U32_LIMIT:
            N = min(M - 1, (U32_LIMIT // n) + rng.randint(100, 1000))
    elif regime == "large_M":
        M = rng.randint(U32_LIMIT, U32_LIMIT + 2000000000)
        n = rng.randint(10, 10000)
        N = rng.randint(10, 10000)
    else:
        M = rng.randint(U32_LIMIT, U32_LIMIT + 1000000000)
        n = 0 if rng.random() < 0.5 else rng.randint(1, 1000)
        N = rng.randint(1, 1000) if n == 0 else 0
    p = {"fn": fn, "M": M, "n": n, "N": N}
    if fn == "stats":
        p["moments"] = rng.choice(["m", "v", "mv"])
    return p


def applies(p):
    if p["n"] <= 0 or p["N"] <= 0:
        return False
    if p["M"] >= U32_LIMIT:
        return True
    if p["fn"] == "var" or (p["fn"] == "stats" and "m" not in p["moments"]):
        return False
    return p["n"] * p["N"] >= U32_LIMIT


def workaround(p):
    M, n, N = p["M"], p["n"], p["N"]
    mean = n / M * N
    if p["fn"] == "mean":
        return float(mean)
    var = (n / M) * (N / (M - 1)) * ((M - n) / M) * (M - N)
    if p["fn"] == "var":
        return float(var)
    if p["moments"] == "m":
        return float(mean)
    if p["moments"] == "v":
        return float(var)
    return [float(mean), float(var)]
