import math
import random


def _is_square(n):
    if n < 0:
        return False
    r = math.isqrt(n)
    return r * r == n


def _is_squarefree(n):
    n = abs(n)
    if n == 0:
        return False
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1
    return True


def sample(rng: random.Random):
    while True:
        a = rng.choice([1, 2, 3])
        b = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        c = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
        if b * b - 4 * a * c != 0:
            break
    sign = rng.choice([-1, 1])
    return {"a": a, "b": b, "c": c, "sign": sign}


def applies(p):
    a, b, c = p["a"], p["b"], p["c"]
    disc = b * b - 4 * a * c
    if _is_square(disc) or b == 0:
        return False
    if a == 1 and b % 2 == 0 and _is_squarefree(disc // 4):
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
