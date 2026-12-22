"""The right-hand derivative limit of (1 - 1/x)**x at x=1 is 1, not 0."""
import math


def cases():
    return [
        ("derivative, right limit at 1", True,
         {"scale": 1, "power": 1, "at": 1, "mode": "derivative"}),
        ("twice the derivative, right limit at 1", True,
         {"scale": 2, "power": 1, "at": 1, "mode": "derivative"}),
        ("minus the derivative, right limit at 1", True,
         {"scale": -1, "power": 1, "at": 1, "mode": "derivative"}),
        ("derivative at 2, where it is continuous", False,
         {"scale": 1, "power": 1, "at": 2, "mode": "derivative"}),
        ("exponent 2*x makes the derivative tend to 0", False,
         {"scale": 1, "power": 2, "at": 1, "mode": "derivative"}),
        ("function itself, rather than its derivative, at 1", False,
         {"scale": 1, "power": 1, "at": 1, "mode": "function"}),
    ]


def observed(p):
    import sympy as sp
    x = sp.Symbol("x")
    f = p["scale"] * (1 - 1/x)**(p["power"] * x)
    if p["mode"] == "derivative":
        f = sp.diff(f, x)
    return float(sp.limit(f, x, p["at"], dir="+"))


def expected(p):
    # Let b = 1 - 1/x and f = s*b**(n*x). Differentiation gives
    # f' = s*n*b**(n*x)*(log(b) + 1/(x - 1)).
    # Near x=1, put t=x-1>0. Then b=t/(1+t) and b**(n*x) is asymptotic
    # to t**n. The dominant derivative term is therefore s*n*t**(n-1):
    # its limit is s when n=1 and 0 when n>1. The function itself tends to 0.
    a, n, s = p["at"], p["power"], p["scale"]
    if a == 1:
        if p["mode"] == "function" or n > 1:
            return 0.0
        return float(s)

    # Away from 1 the base is positive at these test points, so both the
    # function and its derivative are continuous and direct substitution applies.
    b = 1.0 - 1.0/a
    value = s * b**(n*a)
    if p["mode"] == "function":
        return value
    return n * value * (math.log(b) + 1.0/(a - 1))
