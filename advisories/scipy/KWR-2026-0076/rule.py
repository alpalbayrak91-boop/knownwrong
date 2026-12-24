import math
import random

right_by_chance = True
limits = "Excludes the separate x == 0, -0.6745 < nc < 0 sign-flip bug in 1.14.1 cumnor."


def _reg_betainc(a, b, y):
    # Regularized incomplete beta I_y(a, b) via Lentz continued fraction.
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return 1.0
    if y > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_betainc(b, a, 1.0 - y)
    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(y) + b * math.log1p(-y)
    bt = math.exp(ln_bt)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * y / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * y / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-30:
            d = 1e-30
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * y / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-30:
            d = 1e-30
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return bt * h / a


def sample(rng: random.Random):
    df = rng.choice([5.0, 10.0, 30.0, 100.0, 500.0, 3000.0])
    regime = rng.choice(["stuck", "near_cutoff", "normal", "edge_zero"])
    if regime == "edge_zero":
        if rng.random() < 0.5:
            return {"df": df, "nc": 0.0, "x": rng.uniform(-0.2, 0.2)}
        return {"df": df, "nc": rng.uniform(0.5, 4.0), "x": 0.0}
    if regime == "stuck":
        nc = rng.uniform(2.0, 4.5) * rng.choice([-1.0, 1.0])
        x = rng.uniform(0.005, 0.25) * rng.choice([-1.0, 1.0])
    elif regime == "near_cutoff":
        nc = rng.choice([2.0, 2.5, 3.0, 3.5, -3.0])
        x = rng.uniform(0.01, 0.35) * rng.choice([-1.0, 1.0])
    else:
        nc = rng.uniform(-3.0, 3.0)
        x = rng.uniform(0.5, 5.0) * rng.choice([-1.0, 1.0])
    return {"df": df, "nc": nc, "x": x}


def applies(p):
    df, nc, x = p["df"], p["nc"], p["x"]
    if abs(nc) <= 1e-10:
        return False
    if abs(x) <= 1e-10:
        return False
    cent = max(1.0, math.floor(0.5 * nc * nc))
    y = (x * x) / (df + x * x)
    dum1 = _reg_betainc(cent + 0.5, 0.5 * df, y)
    dum2 = _reg_betainc(cent + 1.0, 0.5 * df, y)
    return (dum1 + dum2) < 1e-10


def workaround(p):
    from scipy.stats import nct
    return float(nct.cdf(p["x"], p["df"], p["nc"]))
