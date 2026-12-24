"""Condition and workaround for KWR-2026-0283."""
import math


def sample(rng):
    c = rng.choice([-32425, -17, -1, 1, 1, 5, 32425])
    bucket = rng.choice(["hi", "hi", "mid_bad", "island", "low", "neg"])
    if bucket == "hi":
        r = rng.randint(4901, 50000)
    elif bucket == "mid_bad":
        r = rng.randint(4851, 4885)
    elif bucket == "island":
        r = rng.randint(4886, 4900)
    elif bucket == "low":
        r = rng.randint(1, 4850)
    else:
        r = -rng.randint(1, 40000)
    fa = rng.choice([1, 2, 2, 3, 4, 5])
    fb = rng.choice([-2, -1, 0, 1, 1, 2, 3, 4, 5])
    if fa == 1 and fb == 0:
        fb = 1
    shared = rng.random() < 0.85
    meth = rng.choice(["gcd", "gcd", "poly_gcd"])
    pa = [-c * r, c]
    if shared:
        pb = [-c * fb * r, c * (fb - fa * r), c * fa]
    else:
        pb = [c * fb, c * fa]
    return {"a": pa, "b": pb, "c": c, "r": r, "fa": fa, "fb": fb, "shared": shared, "meth": meth}


def applies(p):
    if not p["shared"]:
        return False
    r, fa, fb = p["r"], p["fa"], p["fb"]
    if r <= 0 or fa < 2 or not (1 <= fb < fa):
        return False
    return 99 * math.isqrt(2 * r + 29) <= 2 * r


def workaround(p):
    from sympy import Poly, Symbol, gcd, gcdex, primitive

    x = Symbol("x")
    a = sum(v * x ** i for i, v in enumerate(p["a"]))
    b = sum(v * x ** i for i, v in enumerate(p["b"]))
    pa = Poly(a, x, domain="ZZ")
    pb = Poly(b, x, domain="ZZ")
    cc = gcd(pa.content(), pb.content())
    _, _, h = gcdex(a, b, x)
    _, prim_h = primitive(h)
    res = Poly(cc * prim_h, x, domain="ZZ")
    if res.LC() < 0:
        res = -res
    return [int(v) for v in reversed(res.all_coeffs())]
