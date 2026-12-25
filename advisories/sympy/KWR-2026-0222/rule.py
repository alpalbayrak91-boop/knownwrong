import math
import random


def _is_square(n):
    if n < 0:
        return False
    r = math.isqrt(n)
    return r * r == n


def _square_part(n):
    n = abs(n)
    sq = 1
    d = 2
    while d * d <= n:
        while n % (d * d) == 0:
            n //= d * d
            sq *= d
        d += 1
    return sq


def sample(rng: random.Random):
    while True:
        bucket = rng.random()
        if bucket < 0.25:
            a = rng.choice([-4, -1, 1, 4])
            if abs(a) == 1:
                b = rng.choice([-6, -4, -2, 2, 4, 6])
            else:
                b = rng.choice([-8, -4, 4, 8])
            c = rng.randint(-8, 8)
        elif bucket < 0.40:
            a = rng.choice([i for i in range(-6, 7) if i != 0])
            b = 0
            c = rng.randint(-8, 8)
        else:
            a = rng.choice([i for i in range(-6, 7) if i != 0])
            b = rng.randint(-8, 8)
            c = rng.randint(-8, 8)
        if b * b - 4 * a * c != 0:
            break
    return {"a": a, "b": b, "c": c, "sign": rng.choice([-1, 1])}


def applies(p):
    a, b, c = p["a"], p["b"], p["c"]
    disc = b * b - 4 * a * c
    if disc == 0 or _is_square(disc) or b == 0:
        return False
    s = math.isqrt(abs(a))
    if s * s == abs(a) and b % (2 * s) == 0:
        d_sq = _square_part(disc)
        if d_sq % (2 * s) == 0 and math.gcd(abs(b) // (2 * s), d_sq // (2 * s)) == 1:
            return False
    return True


def workaround(p):
    import sympy as sp
    x = sp.Symbol("x")
    a, b, c, sign = p["a"], p["b"], p["c"], p["sign"]
    disc = b * b - 4 * a * c
    r1 = (-b + sp.sqrt(disc)) / (2 * a)
    r2 = (-b - sp.sqrt(disc)) / (2 * a)
    r = r1 if sign == 1 else r2
    factored = a * (x - r1) * (x - r2)
    val = complex(sp.residue(1 / factored, x, r).evalf())
    re = round(val.real, 8)
    im = round(val.imag, 8)
    return [0.0 if re == 0.0 else re, 0.0 if im == 0.0 else im]
