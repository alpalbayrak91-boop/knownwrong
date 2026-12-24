"""manualintegrate inserts Abs(sin(k*x)) or Abs(cos(k*x)), giving the wrong sign."""
import math


def cases():
    return [
        ("integrate manual=True, real x, sin<0 at -0.5", True,
         {"fn": "integrate", "trig": "sin", "a": 4, "b": 1, "k": 1,
          "real": True, "manual": True, "point": -0.5}),
        ("manualintegrate, real x, sin<0 at -1.0", True,
         {"fn": "manualintegrate", "trig": "sin", "a": 4, "b": 1, "k": 1,
          "real": True, "manual": True, "point": -1.0}),
        ("Integral.doit(manual=True), real x, cos<0 at 2.0", True,
         {"fn": "doit", "trig": "cos", "a": 4, "b": 1, "k": 1,
          "real": True, "manual": True, "point": 2.0}),
        ("integrate manual=True, real x, k=2, sin(2x)<0 at -0.5", True,
         {"fn": "integrate", "trig": "sin", "a": 9, "b": 2, "k": 2,
          "real": True, "manual": True, "point": -0.5}),
        ("automatic manual=False, real x, same point -0.5", False,
         {"fn": "integrate", "trig": "sin", "a": 4, "b": 1, "k": 1,
          "real": True, "manual": False, "point": -0.5}),
        ("manualintegrate, plain symbol x (no real=True)", False,
         {"fn": "manualintegrate", "trig": "sin", "a": 4, "b": 1, "k": 1,
          "real": False, "manual": True, "point": -1.0}),
        ("integrate manual=True, real x, positive sin at 0.5", False,
         {"fn": "integrate", "trig": "sin", "a": 4, "b": 1, "k": 1,
          "real": True, "manual": True, "point": 0.5}),
    ]


def observed(p):
    import sympy as sp
    x = sp.Symbol("x", real=True) if p["real"] else sp.Symbol("x")
    a, b, k = p["a"], p["b"], p["k"]
    if p["trig"] == "sin":
        integrand = sp.cos(k * x) / (a + b * sp.sin(k * x) ** 2)
    else:
        integrand = sp.sin(k * x) / (a + b * sp.cos(k * x) ** 2)

    if p["fn"] == "manualintegrate":
        antiderivative = sp.integrals.manualintegrate.manualintegrate(integrand, x)
    elif p["fn"] == "doit":
        antiderivative = sp.Integral(integrand, x).doit(manual=p["manual"])
    else:
        antiderivative = sp.integrate(integrand, x, manual=p["manual"])

    slope = sp.diff(antiderivative, x)
    return float(slope.subs(x, p["point"]))


def expected(p):
    t = p["point"]
    a, b, k = p["a"], p["b"], p["k"]
    if p["trig"] == "sin":
        return math.cos(k * t) / (a + b * math.sin(k * t) ** 2)
    return math.sin(k * t) / (a + b * math.cos(k * t) ** 2)
