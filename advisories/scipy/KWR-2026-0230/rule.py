import math
import random


def sample(rng: random.Random):
    alt = rng.choice(["two-sided", "two-sided", "two-sided", "less", "greater"])
    kind = rng.choice(["near_mode_right", "near_mode_left", "exact_mode", "far_from_mode", "boundary"])
    if kind == "boundary":
        a = rng.choice([95, 99, 100, 101, 105, 150, 200])
        table = [[a, a], [a - 2, a]] if rng.random() < 0.5 else [[a - 2, a], [a, a]]
    elif kind == "near_mode_right":
        a = rng.randint(100, 350)
        table = [[a, a], [a - 2, a]]
    elif kind == "near_mode_left":
        a = rng.randint(100, 350)
        table = [[a - 2, a], [a, a]]
    elif kind == "exact_mode":
        a = rng.randint(50, 300)
        table = [[a, a], [a - 1, a]]
    else:
        a = rng.randint(10, 95)
        shift = rng.randint(2, min(10, a - 1))
        table = [[a, a], [a - shift, a]]
    return {"table": table, "alternative": alt}


def applies(p):
    if p["alternative"] != "two-sided":
        return False
    (a, b), (c, d) = p["table"]
    n1, n2, N = a + b, c + d, a + c
    mode = (n1 + 1) * (N + 1) // (n1 + n2 + 2)
    w_obs = math.comb(n1, a) * math.comb(n2, N - a)
    w_mode = math.comb(n1, mode) * math.comb(n2, N - mode)
    if w_obs >= w_mode:
        return False
    return (w_mode - w_obs) / w_mode <= 1e-4


def workaround(p):
    from scipy.stats import fisher_exact, hypergeom

    if p["alternative"] != "two-sided":
        return float(fisher_exact(p["table"], alternative=p["alternative"])[1])
    (a, b), (c, d) = p["table"]
    n1, n2, N = a + b, c + d, a + c
    lo, hi = max(0, N - n2), min(n1, N)
    ks = list(range(lo, hi + 1))
    pmfs = hypergeom.pmf(ks, n1 + n2, n1, N)
    p_obs = pmfs[a - lo]
    return float(min(1.0, sum(x for x in pmfs if x <= p_obs * (1.0 + 1e-12))))
