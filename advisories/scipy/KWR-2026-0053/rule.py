import random

TWO32 = 2**32


def sample(rng: random.Random):
    func = rng.choice(["mean", "stats", "moment", "moment2", "var"])
    mode = rng.randrange(5)
    if mode == 0:
        n = rng.randint(65536, 600000)
        N = rng.randint(max(65536, (TWO32 // n) + 1), max(70000, (TWO32 // n) + 150000))
        M = max(n, N) + rng.randint(10, 300000)
        return {"func": func, "M": M, "n": n, "N": N}
    if mode == 1:
        if rng.random() < 0.45:
            M = rng.randint(2**31 + 100, TWO32 - 100)
        else:
            k = rng.choice([1, 1, 2])
            M = k * TWO32 + rng.randint(100000, TWO32 - 100000)
        n = rng.randint(10, 45000)
        N = rng.randint(10, 45000)
        return {"func": func, "M": M, "n": n, "N": N}
    if mode == 2:
        n = rng.randint(65530, 100000)
        q = TWO32 // n
        N = max(1, q + rng.randint(-5, 6))
        M = max(n, N) + rng.randint(10, 100000)
        return {"func": func, "M": M, "n": n, "N": N}
    if mode == 3:
        M = rng.randint(20, 500000)
        if rng.random() < 0.5:
            return {"func": func, "M": M, "n": 0, "N": rng.randint(1, M - 1)}
        return {"func": func, "M": M, "n": rng.randint(1, M - 1), "N": 0}
    M = rng.randint(20, 200000)
    n = rng.randint(1, min(M - 1, 50000))
    N = rng.randint(1, min(M - 1, 50000))
    return {"func": func, "M": M, "n": n, "N": N}


def applies(p):
    M, n, N = p["M"], p["n"], p["N"]
    if n == 0 or N == 0:
        return False
    if p["func"] == "var":
        return M >= TWO32
    return (n * N >= TWO32) or (M >= TWO32)


def workaround(p):
    M, n, N = float(p["M"]), float(p["n"]), float(p["N"])
    mean = (n / M) * N
    var = N * (n / M) * ((M - n) / M) * ((M - N) / (M - 1.0))
    if p["func"] == "var":
        return float(var)
    if p["func"] == "moment2":
        return float(var + mean * mean)
    return float(mean)
