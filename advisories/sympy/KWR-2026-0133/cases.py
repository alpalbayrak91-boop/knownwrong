"""sympy.geometry.Circle(equation) omits /a on the constant term e, returning a wrong radius whenever a != 1 and e != 0."""


def cases():
    return [
        ("a=2, centre (1,0), r=3 (e=-16)", True,
         {"a": 2, "h": 1, "k": 0, "r": 3, "as_eq": False}),
        ("a=2, centre (5,0), r=4 (e=18 > 0, radius too small)", True,
         {"a": 2, "h": 5, "k": 0, "r": 4, "as_eq": False}),
        ("a=0.5, centre (1,0), r=3 (0 < a < 1)", True,
         {"a": 0.5, "h": 1, "k": 0, "r": 3, "as_eq": False}),
        ("a=-1, centre (5,0), r=3 (negative a)", True,
         {"a": -1, "h": 5, "k": 0, "r": 3, "as_eq": False}),
        ("Eq form with a=2, centre (0,0), r=3", True,
         {"a": 2, "h": 0, "k": 0, "r": 3, "as_eq": True}),
        ("a=2, centre (1,0), r=1 (e = 0)", False,
         {"a": 2, "h": 1, "k": 0, "r": 1, "as_eq": False}),
        ("a=1, centre (1,0), r=3", False,
         {"a": 1, "h": 1, "k": 0, "r": 3, "as_eq": False}),
        ("Eq form with a=1, centre (-2,1), r=4", False,
         {"a": 1, "h": -2, "k": 1, "r": 4, "as_eq": True}),
    ]


def observed(p):
    from sympy import Eq, expand, symbols
    from sympy.geometry import Circle

    x, y = symbols("x y")
    a, h, k, r = p["a"], p["h"], p["k"], p["r"]
    poly = expand(a * ((x - h) ** 2 + (y - k) ** 2 - r ** 2))
    if p.get("as_eq"):
        const = poly.subs({x: 0, y: 0})
        arg = Eq(poly - const, -const)
    else:
        arg = poly
    c = Circle(arg)
    return float(getattr(c, "radius", 0))


def expected(p):
    # a*((x-h)**2 + (y-k)**2 - r**2) = 0 defines a circle of radius r for any nonzero a.
    return float(p["r"])
