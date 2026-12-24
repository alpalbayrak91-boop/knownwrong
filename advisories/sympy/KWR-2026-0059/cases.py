"""expand() splits infinite Sum and Integral objects across additive terms, turning convergent expressions into oo - oo."""


def cases():
    return [
        ("Sum -log(1+3/(4k))+3/(4k), 1..oo", True,
         {"cls": "Sum", "via": "method", "form": "log", "a": 3, "b": 4, "inf": "pos", "basic": True}),
        ("expand(Sum(1/k - 1/(k+1), 1..oo))", True,
         {"cls": "Sum", "via": "func", "form": "tele", "a": 1, "b": 1, "inf": "pos", "basic": True}),
        ("Integral(1/k - 1/(k+1), 1..oo).expand()", True,
         {"cls": "Integral", "via": "method", "form": "tele", "a": 1, "b": 1, "inf": "pos", "basic": True}),
        ("Sum(1/k - 1/(k+1), -oo..-3).expand()", True,
         {"cls": "Sum", "via": "method", "form": "tele", "a": 1, "b": 1, "inf": "neg", "basic": True}),
        ("finite Sum 1..10", False,
         {"cls": "Sum", "via": "method", "form": "tele", "a": 1, "b": 1, "inf": "none", "basic": True}),
        ("finite Integral 1..10", False,
         {"cls": "Integral", "via": "func", "form": "tele", "a": 1, "b": 1, "inf": "none", "basic": True}),
        ("infinite Sum with basic=False", False,
         {"cls": "Sum", "via": "method", "form": "tele", "a": 1, "b": 1, "inf": "pos", "basic": False}),
        ("infinite Sum of single term", False,
         {"cls": "Sum", "via": "method", "form": "single", "a": 1, "b": 2, "inf": "pos", "basic": True}),
    ]


def _build(p):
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
    return cls, cls(body, lim)


def observed(p):
    from sympy import expand

    cls, expr = _build(p)
    if p["via"] == "func":
        res = expand(expr, basic=p["basic"])
    else:
        res = expr.expand(basic=p["basic"])
    return int(res.count(cls))


def expected(p):
    # Infinite sums/integrals must not be split across additive terms (stays 1 object).
    # Single-term bodies and basic=False also stay 1 object.
    # Finite multi-term sums/integrals with basic=True split into 2 objects.
    if p["inf"] == "none" and p["form"] != "single" and p["basic"]:
        return 2
    return 1
