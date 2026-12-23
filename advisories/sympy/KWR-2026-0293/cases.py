"""The manual integrator's Abs(sin(x)) gives the wrong derivative for negative sine."""
import math


def cases():
    return [
        ("manual, negative sine at -0.5", True, {"manual": True, "point": -0.5}),
        ("manual, negative sine at -1.0", True, {"manual": True, "point": -1.0}),
        ("manual, negative sine at -2.0", True, {"manual": True, "point": -2.0}),
        ("automatic, same point -0.5", False, {"manual": False, "point": -0.5}),
        ("automatic, same point -1.0", False, {"manual": False, "point": -1.0}),
        ("automatic, same point -2.0", False, {"manual": False, "point": -2.0}),
    ]


def observed(p):
    import sympy as sp
    x = sp.symbols("x", real=True)
    integrand = sp.cos(x) / (4 + sp.sin(x) ** 2)
    antiderivative = sp.integrate(integrand, x, manual=p["manual"])
    # Differentiating checks the result without depending on its printed form;
    # it also handles an unevaluated Integral returned by newer releases.
    slope = sp.diff(antiderivative, x)
    return float(slope.subs(x, p["point"]))


def expected(p):
    # The correct antiderivative is atan(sin(x)/2)/2 + C, because its
    # derivative is cos(x)/(4 + sin(x)**2).  By the Fundamental Theorem
    # of Calculus, every returned antiderivative must have this slope.
    t = p["point"]
    return math.cos(t) / (4.0 + math.sin(t) ** 2)
