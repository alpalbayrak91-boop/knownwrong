import random


def sample(rng: random.Random):
    cls = rng.choice(["Sum", "Integral"])
    via = rng.choice(["method", "func"])
    inf = rng.choice(["pos", "neg", "none"])
    if inf == "neg":
        form = rng.choice(["tele", "tele", "single"])
    else:
        form = rng.choice(["tele", "log", "single"])
    basic = rng.choice([True, True, True, False])
    a = rng.randint(1, 5)
    b = rng.randint(1, 5)
    return {"cls": cls, "via": via, "form": form, "a": a, "b": b, "inf": inf, "basic": basic}


def applies(p):
    return p["inf"] != "none" and p["form"] != "single" and p["basic"]


def workaround(p):
    from sympy import Integral, Rational, Sum, Symbol, log, oo

    k = Symbol("k")
    a, b = p["a"], p["b"]
    if p["form"] == "log":
        body = -log(1 + Rational(a, b) / k) + Rational(a, b) / k
    elif p["form"] == "tele":
        body = Rational(a, 1) / k - Rational(a, 1) / (k + b)
    else:
        body = Rational(a, b) / k ** 2
    if p["inf"] == "pos":
        lim = (k, 1, oo)
    elif p["inf"] == "neg":
        lim = (k, -oo, -b - 2)
    else:
        lim = (k, 1, 8)
    cls = Sum if p["cls"] == "Sum" else Integral
    expr = cls(body, lim)
    rebuilt = expr.func(expr.function.expand(basic=p["basic"]), *expr.limits)
    return int(rebuilt.count(cls))
