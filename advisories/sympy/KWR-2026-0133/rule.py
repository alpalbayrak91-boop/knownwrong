import random


def sample(rng: random.Random):
    while True:
        a = rng.choice([1, 1, 1, 2, 3, 5, 0.5, 0.25, -1, -2])
        h = rng.randint(-5, 5)
        k = rng.randint(-5, 5)
        r = rng.randint(1, 6)
        as_eq = rng.choice([False, True])
        e = a * (h * h + k * k - r * r)
        # Keep inputs where the affected release does not raise GeometryError (h^2 + k^2 - e >= 0)
        if h * h + k * k - e >= 0:
            return {"a": a, "h": h, "k": k, "r": r, "as_eq": as_eq}


def applies(p):
    a, h, k, r = p["a"], p["h"], p["k"], p["r"]
    e = a * (h * h + k * k - r * r)
    return a != 1 and e != 0 and (h * h + k * k - e >= 0)


def workaround(p):
    from sympy import Eq, expand, symbols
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
    coeff = expr.coeff(x, 2)
    return float(Circle(expand(expr / coeff)).radius)
