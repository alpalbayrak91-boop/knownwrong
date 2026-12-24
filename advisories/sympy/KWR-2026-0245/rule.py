import random


def sample(rng: random.Random):
    a = rng.choice([1, 2, 3])
    at = a if rng.random() < 0.7 else a + 1
    power = rng.choice([1, 1, 2])
    mode = rng.choice(["derivative", "quotient", "function"])
    fn = rng.choice(["limit", "expr_limit", "gruntz"])
    direction = rng.choice([None, "+", "-"]) if fn == "gruntz" else rng.choice([None, "+", "-", "+-"])
    scale = rng.choice([-3, -2, -1, 1, 2, 3])
    return {"fn": fn, "a": a, "scale": scale, "power": power, "at": at, "dir": direction, "mode": mode}


def applies(p):
    return p["at"] == p["a"] and p["power"] == 1 and p["mode"] in ("derivative", "quotient")


def _lim(sp, expr, x, at, fn, direction):
    if fn == "gruntz":
        return sp.gruntz(expr, x, at, dir="+" if direction is None else direction)
    if fn == "expr_limit":
        return expr.limit(x, at) if direction is None else expr.limit(x, at, dir=direction)
    return sp.limit(expr, x, at) if direction is None else sp.limit(expr, x, at, dir=direction)


def workaround(p):
    import sympy as sp
    x = sp.Symbol("x")
    a = p["a"]
    s = p["scale"]
    n = p["power"]
    b = 1 - a / x
    g = n * x / a
    at, fn, d = p["at"], p["fn"], p["dir"]
    if p["mode"] == "function":
        return float(_lim(sp, s * b ** g, x, at, fn, d))
    # Split b**g into b**(g - 1) and b in separate limit() calls so SymPy 1.13
    # does not recombine them before gruntz runs.
    if p["mode"] == "quotient":
        res = s * _lim(sp, b ** (g - 1), x, at, fn, d) * _lim(sp, b / (x - a), x, at, fn, d)
    else:
        inner = sp.diff(g, x) * b * sp.log(b) + g * sp.diff(b, x)
        res = s * _lim(sp, b ** (g - 1), x, at, fn, d) * _lim(sp, inner, x, at, fn, d)
    return float(res)
