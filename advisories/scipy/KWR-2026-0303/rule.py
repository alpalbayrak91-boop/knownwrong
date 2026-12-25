import math
import random

TWO51 = 2251799813685248.0


def sample(rng: random.Random):
    fn = rng.choice(["j0", "y0", "j1", "jv0", "jv1", "yv0", "jn0", "jn1", "yn0"])
    allow_neg = fn in ("j0", "j1", "jv0", "jv1", "jn0", "jn1")
    sign = rng.choice([-1.0, 1.0]) if allow_neg and rng.random() < 0.45 else 1.0
    mode = rng.randrange(5)

    if mode == 0:
        mag = 10.0 ** rng.uniform(15.4, 20.0)
        return {"func": fn, "x": sign * mag}
    if mode == 1:
        if fn in ("jv0", "jv1", "yv0", "jn0", "jn1"):
            mag = TWO51 * rng.choice([rng.uniform(0.4, 0.99), rng.uniform(1.01, 2.5)])
        else:
            mag = 10.0 ** rng.uniform(12.0, 15.8)
        return {"func": fn, "x": sign * mag}
    if mode == 2:
        mag = rng.uniform(12.0, 800.0)
        return {"func": fn, "x": sign * mag}
    if mode == 3:
        if fn in ("jv0", "jv1", "yv0", "jn0", "jn1"):
            mag = 10.0 ** rng.uniform(9.0, 15.3)
        else:
            mag = 10.0 ** rng.uniform(4.0, 9.0)
        return {"func": fn, "x": sign * mag}
    mag = rng.uniform(0.05, 11.5)
    return {"func": fn, "x": sign * mag}


def applies(p):
    fn, ax = p["func"], abs(p["x"])
    if fn in ("jv0", "jv1", "yv0", "jn0", "jn1"):
        return ax > TWO51
    return ax >= 1e11


def _hankel_eval(fn, x):
    ax = abs(x)
    nu = 1.0 if fn in ("j1", "jv1", "jn1") else 0.0
    mu = 4.0 * nu * nu
    pv, qv, term = 1.0, 0.0, 1.0
    for m in range(1, 8):
        term *= (mu - (2 * m - 1) ** 2) / (m * 8.0 * ax)
        if m % 2 == 1:
            qv += (1.0 if (m // 2) % 2 == 0 else -1.0) * term
        else:
            pv += (1.0 if (m // 2) % 2 == 0 else -1.0) * term
    scale = math.sqrt(1.0 / (math.pi * ax))
    ca, sa = math.cos(ax), math.sin(ax)
    if fn in ("j0", "jv0", "jn0"):
        return scale * (pv * (ca + sa) - qv * (sa - ca))
    if fn in ("y0", "yv0", "yn0"):
        return scale * (pv * (sa - ca) + qv * (ca + sa))
    val = scale * (pv * (sa - ca) + qv * (ca + sa))
    return -val if x < 0.0 else val


def workaround(p):
    import scipy.special as sp

    fn, x = p["func"], p["x"]
    ax = abs(x)
    cutoff = 2251799813685248.0 if fn in ("jv0", "jv1", "yv0", "jn0", "jn1") else 1e11
    if ax >= cutoff:
        return float(_hankel_eval(fn, x))
    if fn == "j0":
        return float(sp.j0(x))
    if fn == "y0":
        return float(sp.y0(x))
    if fn == "j1":
        return float(sp.j1(x))
    if fn == "jv0":
        return float(sp.jv(0, x))
    if fn == "jv1":
        return float(sp.jv(1, x))
    if fn == "jn0":
        return float(sp.jn(0, x))
    if fn == "jn1":
        return float(sp.jn(1, x))
    if fn == "yn0":
        return float(sp.yn(0, x))
    return float(sp.yv(0, x))
