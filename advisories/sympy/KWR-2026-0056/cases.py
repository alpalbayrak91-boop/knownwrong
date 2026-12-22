"""sympy: evalf(subs=...) of a negative power at a zero base returns 0 instead of zoo."""
import math


def cases():
    return [
        ("1/x at x=0", True, {"expr": "1/x", "subs": {"x": 0}}),
        ("x**-2 at x=0", True, {"expr": "x**-2", "subs": {"x": 0}}),
        ("1/x**3 at x=0", True, {"expr": "1/x**3", "subs": {"x": 0}}),
        ("1/x at x=2", False, {"expr": "1/x", "subs": {"x": 2}}),
        ("x**-2 at x=3", False, {"expr": "x**-2", "subs": {"x": 3}}),
        ("1/x**3 at x=-2", False, {"expr": "1/x**3", "subs": {"x": -2}}),
    ]


def expected(p):
    # Each expression is a reciprocal power of the symbol x with exponent -n.
    # Substituting the value gives the finite number 1/x**n when x != 0, and
    # complex infinity (zoo) when x == 0, since 1/0 is not a finite number.
    expr = p["expr"]
    xv = p["subs"]["x"]
    if expr == "1/x":
        n = 1
    elif expr == "x**-2":
        n = 2
    elif expr == "1/x**3":
        n = 3
    else:
        raise ValueError(expr)
    if xv == 0:
        return "zoo"
    return float(1.0 / xv ** n)


def observed(p):
    import sympy as sp
    x = sp.Symbol("x")
    expr = sp.sympify(p["expr"])
    return str(expr.evalf(subs={x: p["subs"]["x"]}))


def same(a, b):
    # Compare numerically when both sides are finite numbers, else compare strings.
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12)
