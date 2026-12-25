import math
import random

_LG = [math.lgamma(i + 1) for i in range(450)]
_TAIL_SEEDS = [
    [[72, 10], [67, 2]],
    [[47, 26], [19, 27]],
    [[19, 16], [79, 10]],
    [[14, 81], [27, 83]],
    [[22, 32], [62, 21]],
    [[57, 21], [34, 30]],
    [[54, 53], [8, 44]],
    [[28, 80], [65, 4]],
    [[7, 27], [38, 67]],
    [[29, 29], [86, 31]],
    [[41, 17], [104, 25]],
    [[10, 51], [45, 63]],
    [[30, 75], [15, 81]],
    [[28, 65], [80, 4]],
]


def _lcomb(n, k):
    return _LG[n] - _LG[k] - _LG[n - k]


def _orient(t, idx):
    (a, b), (c, d) = t
    if idx == 1:
        return [[b, a], [d, c]]
    if idx == 2:
        return [[c, d], [a, b]]
    if idx == 3:
        return [[d, c], [b, a]]
    return [[a, b], [c, d]]


def _fast_opposite_tail(rng):
    for _ in range(18):
        n1 = rng.randint(20, 120)
        n2 = rng.randint(20, 120)
        if n1 == n2:
            n2 += 5
        N = rng.randint(10, n1 + n2 - 10)
        lo, hi = max(0, N - n2), min(n1, N)
        mode = int((N + 1) * (n1 + 1) / (n1 + n2 + 2))
        lw_mode = _lcomb(n1, mode) + _lcomb(n2, N - mode)
        left = sorted((_lcomb(n1, k) + _lcomb(n2, N - k), k) for k in range(lo, mode))
        right = sorted((_lcomb(n1, k) + _lcomb(n2, N - k), k) for k in range(mode + 1, hi + 1))
        if not left or not right:
            continue
        j = 0
        hits = []
        for lwl, kl in left:
            if lw_mode - lwl < 0.7:
                continue
            while j < len(right) and right[j][0] <= lwl:
                j += 1
            if j < len(right) and (right[j][0] - lwl) <= 1.01e-4:
                wl = math.comb(n1, kl) * math.comb(n2, N - kl)
                wr = math.comb(n1, right[j][1]) * math.comb(n2, N - right[j][1])
                if wl < wr and wr * 9999 <= wl * 10000:
                    hits.append(kl)
        if hits:
            a = rng.choice(hits)
            return _orient([[a, n1 - a], [N - a, n2 - (N - a)]], rng.randrange(4))
    return _orient(rng.choice(_TAIL_SEEDS), rng.randrange(4))


def sample(rng: random.Random):
    alt = rng.choice(["two-sided", "two-sided", "two-sided", "less", "greater"])
    mode = rng.randrange(6)
    if mode == 0:
        return {"table": _fast_opposite_tail(rng), "alternative": "two-sided"}
    if mode == 1:
        a = rng.randint(101, 400)
        table = [[a, a], [a - 2, a]] if rng.random() < 0.5 else [[a - 2, a], [a, a]]
        return {"table": table, "alternative": alt}
    if mode == 2:
        a = rng.choice([95, 99, 100, 101, 105, 150, 200])
        table = [[a, a], [a - 2, a]] if rng.random() < 0.5 else [[a - 2, a], [a, a]]
        return {"table": table, "alternative": alt}
    if mode == 3:
        a = rng.randint(30, 300)
        return {"table": [[a, a], [a - 1, a]], "alternative": alt}
    if mode == 4:
        z = rng.choice([
            [[0, rng.randint(1, 30)], [0, rng.randint(1, 30)]],
            [[0, rng.randint(5, 40)], [rng.randint(5, 40), rng.randint(5, 40)]],
            [[rng.randint(1, 20), 0], [rng.randint(1, 20), 0]],
        ])
        return {"table": z, "alternative": alt}
    table = [[rng.randint(1, 75), rng.randint(1, 75)], [rng.randint(1, 75), rng.randint(1, 75)]]
    return {"table": table, "alternative": alt}


def applies(p):
    if p["alternative"] != "two-sided":
        return False
    (a, b), (c, d) = p["table"]
    n1, n2, N = a + b, c + d, a + c
    if n1 == 0 or n2 == 0 or N == 0 or (b + d) == 0:
        return False
    lo, hi = max(0, N - n2), min(n1, N)
    mode = int((N + 1) * (n1 + 1) / (n1 + n2 + 2))
    weights = {k: math.comb(n1, k) * math.comb(n2, N - k) for k in range(lo, hi + 1)}
    w_obs = weights[a]
    w_mode = weights[mode]
    total = math.comb(n1 + n2, N)
    true_num = sum(w for w in weights.values() if w <= w_obs)
    w_max = w_mode if w_mode >= w_obs else w_obs
    if (w_max - w_obs) * 10000 <= w_max:
        return true_num < total
    opp = range(mode, hi + 1) if a < mode else range(lo, mode + 1)
    return any(w_obs < weights[k] and weights[k] * 9999 <= w_obs * 10000 for k in opp)


def workaround(p):
    from scipy.stats import fisher_exact, hypergeom

    if p["alternative"] != "two-sided":
        return float(fisher_exact(p["table"], alternative=p["alternative"])[1])
    (a, b), (c, d) = p["table"]
    n1, n2, N = a + b, c + d, a + c
    if n1 == 0 or n2 == 0 or N == 0 or (b + d) == 0:
        return 1.0
    lo, hi = max(0, N - n2), min(n1, N)
    ks = list(range(lo, hi + 1))
    pmfs = hypergeom.pmf(ks, n1 + n2, n1, N)
    p_obs = pmfs[a - lo]
    return float(min(1.0, sum(x for x in pmfs if x <= p_obs * (1.0 + 1e-12))))
