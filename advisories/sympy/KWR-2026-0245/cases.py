"""gruntz drops the leading term for vanishing-base powers times 1/(x-a) poles."""
import math


def cases():
    return [
        ("derivative, a=1, right limit at 1", True,
         {"fn": "limit", "a": 1, "scale": 1, "power": 1, "at": 1, "dir": "+", "mode": "derivative"}),
        ("derivative, a=1, twice the derivative, gruntz", True,
         {"fn": "gruntz", "a": 1, "scale": 2, "power": 1, "at": 1, "dir": "+", "mode": "derivative"}),
        ("quotient, a=2, Expr.limit at 2", True,
         {"fn": "expr_limit", "a": 2, "scale": -1, "power": 1, "at": 2, "dir": "+", "mode": "quotient"}),
        ("derivative, a=1, default dir", True,
         {"fn": "limit", "a": 1, "scale": 1, "power": 1, "at": 1, "dir": None, "mode": "derivative"}),
        ("derivative at 2 (continuous point)", False,
         {"fn": "limit", "a": 1, "scale": 1, "power": 1, "at": 2, "dir": "+", "mode": "derivative"}),
        ("exponent 2*x makes the derivative tend to 0", False,
         {"fn": "limit", "a": 1, "scale": 1, "power": 2, "at": 1, "dir": "+", "mode": "derivative"}),
        ("function itself, rather than derivative or quotient, at 1", False,
         {"fn": "limit", "a": 1, "scale": 1, "power": 1, "at": 1, "dir": "+", "mode": "function"}),
    ]


def _call_limit(sp, expr, x, at, fn, direction):
    if fn == "gruntz":
        return sp.gruntz(expr, x, at, dir="+" if direction is None else direction)
    if fn == "expr_limit":
        return expr.limit(x, at) if direction is None else expr.limit(x, at, dir=direction)
    return sp.limit(expr, x, at) if direction is None else sp.limit(expr, x, at, dir=direction)


def observed(p):
    import sympy as sp
    x = sp.Symbol("x")
    a = p["a"]
    s = p["scale"]
    n = p["power"]
    f = s * (1 - a / x) ** (n * x / a)
    if p["mode"] == "derivative":
        f = sp.diff(f, x)
    elif p["mode"] == "quotient":
        f = f / (x - a)
    res = _call_limit(sp, f, x, p["at"], p["fn"], p["dir"])
    return float(res)


def expected(p):
    # Let b = 1 - a/x and f = s * b**(n*x/a). Near x = a, set t = x - a:
    # b = t/(a + t) ~ t/a, so b**(n*x/a) ~ (t/a)**n.
    # For quotient f/(x-a), limit as x->a is s/a for n=1 and 0 for n>1.
    # For derivative f' = s*(n/a)*b**(n*x/a)*(log(b) + a/(x-a)), limit is s/a for n=1 and 0 for n>1.
    # The function f itself tends to 0 as x->a.
    a, n, s, at = p["a"], p["power"], p["scale"], p["at"]
    if at == a:
        if p["mode"] == "function" or n > 1:
            return 0.0
        return float(s) / float(a)

    b = 1.0 - float(a) / float(at)
    val = s * (b ** (n * at / float(a)))
    if p["mode"] == "function":
        return val
    if p["mode"] == "quotient":
        return val / (at - a)
    return (n / float(a)) * val * (math.log(b) + float(a) / (at - a))
