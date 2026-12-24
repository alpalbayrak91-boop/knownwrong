import math
import random


def _cdf(x_s, n, prob):
    if x_s < 0:
        return 0.0
    k_max = math.floor(x_s)
    mass = prob ** n
    cdf = mass
    for k in range(1, k_max + 1):
        mass *= (n + k - 1) * (1.0 - prob) / k
        cdf += mass
    return min(1.0, cdf)


def sample(rng: random.Random):
    length = rng.choice([2, 3, 4, 5])
    loc = rng.choice([0, 0, 0, 3])
    use_float = rng.random() < 0.2
    if use_float:
        xs = [loc + rng.randint(0, 14) + rng.choice([0.0, 0.25, 0.5, 0.75]) for _ in range(length)]
    else:
        xs = [loc + rng.randint(0, 14) for _ in range(length)]
    if rng.random() < 0.35:
        xs.sort()
    elif rng.random() < 0.25:
        xs.sort(reverse=True)

    param_mode = rng.choice(["scalar", "scalar", "array_p", "array_n"])
    if param_mode == "scalar":
        n = rng.choice([2, 4, 4.8, 6.5])
        p = rng.choice([0.25, 0.45, 0.65, 0.8])
    elif param_mode == "array_p":
        n = rng.choice([3.0, 4.8])
        p = [rng.choice([0.15, 0.45, 0.85]) for _ in range(length)]
    else:
        n = [rng.choice([0.8, 3.5, 8.0]) for _ in range(length)]
        p = rng.choice([0.35, 0.55])
    return {"x": xs, "n": n, "p": p, "loc": loc}


def applies(p):
    xs = p["x"]
    k = len(xs)
    ns = p["n"] if isinstance(p["n"], list) else [p["n"]] * k
    ps = p["p"] if isinstance(p["p"], list) else [p["p"]] * k
    loc = p.get("loc", 0)
    seen_high = False
    for x, n, prob in zip(xs, ns, ps):
        x_s = x - loc
        if x_s < 0:
            continue
        c = _cdf(x_s, n, prob)
        if c > 0.5:
            if x_s != math.floor(x_s):
                return True
            seen_high = True
        else:
            if seen_high:
                return True
    return False


def workaround(p):
    import numpy as np
    from scipy.stats import nbinom

    x, n, prob, loc = p["x"], p["n"], p["p"], p.get("loc", 0)
    cdf = np.asarray(nbinom.cdf(x, n, prob, loc=loc), dtype=float)
    sf = np.asarray(nbinom.sf(x, n, prob, loc=loc), dtype=float)
    with np.errstate(divide="ignore"):
        out = np.where(cdf > 0.5, np.log1p(-sf), np.log(cdf))
    return [float(v) for v in np.asarray(out, dtype=float).ravel()]
