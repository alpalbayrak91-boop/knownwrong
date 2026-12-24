import math
import random


def sample(rng: random.Random):
    fn = rng.choice(["score_test", "test_prop"])
    cmp_ = rng.choice(["diff", "diff", "diff", "ratio", "odds-ratio"])
    n1 = rng.randint(15, 80)
    n0 = rng.randint(15, 80)
    x1 = rng.randint(max(2, n1 // 5), min(n1 - 2, 4 * n1 // 5))
    if cmp_ == "diff" and rng.random() < 0.2:
        x0 = n0
        d = rng.choice([0.05, 0.1, 0.2, 0.3])
    else:
        x0 = rng.randint(max(2, n0 // 5), min(n0 - 2, 4 * n0 // 5))
        if cmp_ == "diff":
            d = 0.0 if rng.random() < 0.25 else rng.choice([-0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2])
        else:
            d = rng.choice([0.5, 0.8, 1.0, 1.5, 2.0])
    return {"fn": fn, "compare": cmp_, "x1": x1, "n1": n1, "x0": x0, "n0": n0, "d": d}


def applies(p):
    return p["compare"] == "diff" and p["d"] != 0.0 and p["x0"] < p["n0"]


def workaround(p):
    from scipy.optimize import brentq
    x1, n1, x0, n0, d = p["x1"], p["n1"], p["x0"], p["n0"], p["d"]
    eps = 1e-12
    lo = max(0.0, -d) + eps
    hi = min(1.0, 1.0 - d) - eps
    p0 = float(brentq(
        lambda v: x1 / (v + d) - (n1 - x1) / (1.0 - v - d) + x0 / v - (n0 - x0) / (1.0 - v),
        lo, hi,
    ))
    if p["fn"] == "score_test":
        return p0
    p1 = p0 + d
    nobs = n1 + n0
    var = (p1 * (1.0 - p1) / n1 + p0 * (1.0 - p0) / n0) * (nobs / (nobs - 1.0))
    return float(((x1 / n1 - x0 / n0) - d) / math.sqrt(var))
