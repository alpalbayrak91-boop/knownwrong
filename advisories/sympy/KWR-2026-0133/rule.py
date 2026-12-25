import random


def sample(rng: random.Random):
    while True:
        a = rng.choice([1, 1, 1, 2, 3, 5, 10, 0.5, 0.25, -0.5, -1, -2, -3])
        h = rng.randint(-6, 6)
        k = rng.randint(-6, 6)
        # Include degenerate circles (r = 0), which SymPy returns as Point2D.
        r = rng.choice([0, 1, 2, 3, 4, 5, 6])
        as_eq = rng.choice([False, True])
        e = a * (h * h + k * k - r * r)
        # Keep inputs where the affected release does not raise GeometryError.
        if h * h + k * k - e >= 0:
            return {"a": a, "h": h, "k": k, "r": r, "as_eq": as_eq}


def applies(p):
    a, h, k, r = p["a"], p["h"], p["k"], p["r"]
    e = a * (h * h + k * k - r * r)
    return a != 1 and e != 0 and (h * h + k * k - e >= 0)


def workaround(p):
    from sympy import Eq, Float, expand, nsimplify, symbols
    from sympy.geometry import Circle

    x, y = symbols("x y")
    a, h, k, r = p["a"], p["h"], p["k"], p["r"]
    poly = expand(a * ((x - h) ** 2 + (y - k) ** 2 - r ** 2))
    if p.get("as_eq"):
        const = poly.subs({x: 0, y: 0})
        eq = Eq(poly - const, -const)
        expr = expand(eq.lhs - eq.rhs)
    else:
        expr = poly
    if expr.has(Float):
        expr = nsimplify(expr, rational=True)
    coeff = expr.coeff(x, 2)
    c = Circle(expand(expr / coeff))
    return float(getattr(c, "radius", 0))
