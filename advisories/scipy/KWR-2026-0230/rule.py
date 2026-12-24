import math
import random

_OPP_TABLES = [
    [[167, 30], [63, 36]],
    [[66, 93], [86, 113]],
    [[87, 71], [150, 78]],
    [[65, 101], [71, 62]],
    [[32, 84], [89, 48]],
]


def sample(rng: random.Random):
    alt = rng.choice(["two-sided", "two-sided", "two-sided", "greater", "less"])
    kind = rng.choice(["mode_in", "mode_out", "opp_in", "exact_mode", "random"])
    if kind == "mode_in":
        a = rng.randint(105, 400)
        tbl = [[a, a], [a - 2, a]]
    elif kind == "mode_out":
        a = rng.randint(15, 95)
        tbl = [[a, a], [a - 2, a]]
    elif kind == "opp_in":
        t = rng.choice(_OPP_TABLES)
        if rng.random() < 0.5:
            tbl = [[t[0][0], t[1][0]], [t[0][1], t[1][1]]]
        else:
            tbl = [list(r) for r in t]
    elif kind == "exact_mode":
        a = rng.randint(20, 300)
        tbl = [[a, a], [a - 1, a]]
    else:
        a = rng.randint(5, 80)
        b = rng.randint(5, 80)
        c = rng.randint(5, 80)
        d = rng.randint(5, 80)
        tbl = [[a, b], [c, d]]
    return {"table": tbl, "alternative": alt}


def applies(p):
    if p["alternative"] != "two-sided":
        return False
    (a, b), (c, d) = p["table"]
    n1, n2 = a + b, c + d
    N = a + c
    lo, hi = max(0, N - n2), min(n1, N)
    mode = (N + 1) * (n1 + 1) // (n1 + n2 + 2)
    w_obs = math.comb(n1, a) * math.comb(n2, N - a)
    w_mode = math.comb(n1, mode) * math.comb(n2, N - mode)
    if w_obs < w_mode and (w_mode - w_obs) / w_mode <= 1e-4:
        return True
    if a < mode:
        rng = range(mode + 1, hi + 1)
    elif a > mode:
        rng = range(lo, mode)
    else:
        return False
    for k in rng:
        w = math.comb(n1, k) * math.comb(n2, N - k)
        if w > w_obs and (w - w_obs) / w <= 1e-4:
            return True
    return False


def workaround(p):
    (a, b), (c, d) = p["table"]
    n1, n2 = a + b, c + d
    N = a + c
    lo, hi = max(0, N - n2), min(n1, N)
    weights = {k: math.comb(n1, k) * math.comb(n2, N - k) for k in range(lo, hi + 1)}
    if p["alternative"] == "two-sided":
        num = sum(w for w in weights.values() if w <= weights[a])
    elif p["alternative"] == "greater":
        num = sum(weights[k] for k in range(a, hi + 1))
    else:
        num = sum(weights[k] for k in range(lo, a + 1))
    return num / math.comb(n1 + n2, N)
