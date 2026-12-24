import math
import random


def _term(num, den):
    return 0.0 if num == 0 else num / den


def _score_eq(v, x1, n1, x0, n0, d):
    return _term(x1, v + d) - _term(n1 - x1, 1.0 - v - d) + _term(x0, v) - _term(n0 - x0, 1.0 - v)


def sample(rng: random.Random):
    fn = rng.choice(["score_test", "test_prop"])
    cmp_ = rng.choice(["diff", "diff", "diff", "ratio", "odds-ratio"])
    n1 = rng.choice([5, 10, 20, 34, 50, 100])
    n0 = rng.choice([5, 10, 20, 34, 50, 100])
    r = rng.random()
    if cmp_ == "diff" and r < 0.12:
        x0 = n0
        x1 = rng.randint(1, n1 - 1)
    elif cmp_ == "diff" and r < 0.22:
        x0 = 0
        x1 = rng.randint(1, n1 - 1)
    elif cmp_ == "diff" and r < 0.30:
        x1 = n1
        x0 = rng.randint(1, n0 - 1)
    else:
        x1 = rng.randint(1, n1 - 1)
        x0 = rng.randint(1, n0 - 1)

    if cmp_ == "diff":
        rr = rng.random()
        if rr < 0.18:
            d = 0.0
        elif rr < 0.25 and x1 / n1 != x0 / n0:
            d = round(x1 / n1 - x0 / n0, 6)
            if abs(d) >= 0.9 or d == 0.0:
                d = 0.15
        else:
            d = rng.choice([-0.4, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.4])
    else:
        d = rng.choice([0.5, 0.8, 1.0, 1.5, 2.0])
    return {"fn": fn, "compare": cmp_, "x1": x1, "n1": n1, "x0": x0, "n0": n0, "d": d}


def applies(p):
    return p["compare"] == "diff" and p["d"] != 0.0 and p["x0"] < p["n0"]


def workaround(p):
    from scipy.optimize import brentq
    x1, n1, x0, n0, d = p["x1"], p["n1"], p["x0"], p["n0"], p["d"]
    lo = max(0.0, -d)
    hi = min(1.0, 1.0 - d)
    eps = min(1e-12, (hi - lo) * 1e-6)
    f_lo = _score_eq(lo + eps, x1, n1, x0, n0, d)
    f_hi = _score_eq(hi - eps, x1, n1, x0, n0, d)
    if f_lo <= 0.0:
        p0 = lo
    elif f_hi >= 0.0:
        p0 = hi
    else:
        p0 = float(brentq(lambda v: _score_eq(v, x1, n1, x0, n0, d), lo + eps, hi - eps))
    if p["fn"] == "score_test":
        return p0
    p1 = p0 + d
    nobs = n1 + n0
    var = (p1 * (1.0 - p1) / n1 + p0 * (1.0 - p0) / n0) * (nobs / (nobs - 1.0))
    return float(((x1 / n1 - x0 / n0) - d) / math.sqrt(var))
