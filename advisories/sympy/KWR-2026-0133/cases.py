"""sympy.geometry.Circle(equation) returns a wrong radius for scaled circle equations with a > 1 and e < 0."""
import math


def cases():
    return [
        ("a=2, centre (1,0), r=3", True,
         {"a": 2, "h": 1, "k": 0, "r": 3}),
        ("a=3, centre (0,0), r=2", True,
         {"a": 3, "h": 0, "k": 0, "r": 2}),
        ("a=5, centre (-2,1), r=4", True,
         {"a": 5, "h": -2, "k": 1, "r": 4}),
        ("a=2, centre (1,0), r=1 (e = 0)", False,
         {"a": 2, "h": 1, "k": 0, "r": 1}),
        ("a=1, centre (1,0), r=3", False,
         {"a": 1, "h": 1, "k": 0, "r": 3}),
        ("a=1, centre (-2,1), r=4", False,
         {"a": 1, "h": -2, "k": 1, "r": 4}),
    ]


def observed(p):
    from sympy import symbols
    from sympy.geometry import Circle
    x, y = symbols("x y")
    a, h, k, r = p["a"], p["h"], p["k"], p["r"]
    # a * ((x - h)**2 + (y - k)**2 - r**2), expanded so the x**2 coefficient is a
    eq = a * (x ** 2 - 2 * h * x + h ** 2 + y ** 2 - 2 * k * y + k ** 2 - r ** 2)
    return float(Circle(eq).radius)


def expected(p):
    # The equation a*((x-h)**2 + (y-k)**2 - r**2) = 0 describes the circle with
    # centre (h, k) and radius r for any nonzero a; the radius is r.
    return float(p["r"])
