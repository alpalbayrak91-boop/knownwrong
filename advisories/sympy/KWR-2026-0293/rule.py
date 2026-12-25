import math
import random


def sample(rng: random.Random):
    fn = rng.choice(["integrate", "doit", "manualintegrate"])
    trig = rng.choice(["sin", "cos"])
    a = rng.choice([1, 2, 4, 9])
    b = rng.choice([1, 2, 3])
    k = rng.choice([-2, -1, 1, 2]) if trig == "sin" else rng.choice([-1, 1])
    real = rng.choice([True, True, False])
    manual = rng.choice([True, False]) if fn == "manualintegrate" else rng.choice([True, True, False])
    point = rng.choice([-2.5, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 2.5])
    return {
        "fn": fn,
        "trig": trig,
        "a": a,
        "b": b,
        "k": k,
        "real": real,
        "manual": manual,
        "point": point,
    }


def applies(p):
    if not p["real"]:
        return False
    if p["fn"] != "manualintegrate" and not p["manual"]:
        return False
    t = abs(p["k"]) * p["point"]
    if p["trig"] == "sin":
        return math.sin(t) < 0 and abs(math.cos(t)) > 1e-12
    return math.cos(t) < 0 and abs(math.sin(t)) > 1e-12


def workaround(p):
    import sympy as sp
    x = sp.Symbol("x", real=True) if p["real"] else sp.Symbol("x")
    a, b, k = p["a"], p["b"], p["k"]
    if p["trig"] == "sin":
        integrand = sp.cos(k * x) / (a + b * sp.sin(k * x) ** 2)
    else:
        integrand = sp.sin(k * x) / (a + b * sp.cos(k * x) ** 2)
    antiderivative = sp.integrate(integrand, x, manual=False)
    slope = sp.diff(antiderivative, x)
    return float(slope.subs(x, p["point"]))
