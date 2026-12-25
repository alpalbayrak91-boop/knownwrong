"""A float ellipse radius makes SymPy 1.12 discard a near-vertex crossing."""
from fractions import Fraction


def cases():
    exact_A = ("1/1000", -1)
    exact_B = ("1/1250", "-17/10")
    return [
        ("issue example: float ray and float radii", True,
         {"A": (0.001, -1.0), "B": (0.0008, -1.7), "h": 4.0, "v": 2.0}),
        ("exact ray still fails with float radii", True,
         {"A": exact_A, "B": exact_B, "h": 4.0, "v": 2.0}),
        ("exact ray with only vradius floating", True,
         {"A": exact_A, "B": exact_B, "h": 4, "v": 2.0}),
        ("exact ray with only hradius floating", True,
         {"A": exact_A, "B": exact_B, "h": 4.0, "v": 2}),
        ("different ellipse (2.0, 3.0) steep ray near vertex", True,
         {"A": (0.001, -1.5), "B": (0.0005, -2.55), "h": 2.0, "v": 3.0}),
        ("shallow ray near horizontal vertex with float radii", True,
         {"A": (-1.0, 0.001), "B": (-1.7, 0.0008), "h": 2.0, "v": 4.0}),
        ("translated center (10, 20) steep ray near vertex", True,
         {"A": (10.001, 19.0), "B": (10.0008, 18.3), "h": 4.0, "v": 2.0, "center": (10, 20)}),
        ("near miss: same exact ray, integer radii", False,
         {"A": exact_A, "B": exact_B, "h": 4, "v": 2}),
        ("near miss: same float ray, integer radii", False,
         {"A": (0.001, -1.0), "B": (0.0008, -1.7), "h": 4, "v": 2}),
        ("near miss: vertical float ray", False,
         {"A": (0.001, -1.0), "B": (0.001, -1.7), "h": 4.0, "v": 2.0}),
        ("near miss: circular float ellipse", False,
         {"A": (0.001, -1.0), "B": (0.0008, -1.7), "h": 2.0, "v": 2.0}),
        ("near miss: moderate oblique ray with float radii", False,
         {"A": (0.2, -1.0), "B": (0.6, -1.7), "h": 4.0, "v": 2.0}),
    ]


def _ray_ellipse_hit_count(p):
    cx, cy = (Fraction(str(v)) for v in p.get("center", (0, 0)))
    ax, ay = Fraction(str(p["A"][0])) - cx, Fraction(str(p["A"][1])) - cy
    bx, by = Fraction(str(p["B"][0])) - cx, Fraction(str(p["B"][1])) - cy
    h, v = Fraction(str(p["h"])), Fraction(str(p["v"]))
    dx, dy = bx - ax, by - ay

    a = dx * dx / (h * h) + dy * dy / (v * v)
    b = 2 * (ax * dx / (h * h) + ay * dy / (v * v))
    c = ax * ax / (h * h) + ay * ay / (v * v) - 1
    disc = b * b - 4 * a * c
    if disc < 0:
        return 0
    if disc == 0:
        return int(-b >= 0)

    hits = 0
    for sign in (1, -1):
        if sign == 1:
            nonnegative = (-b >= 0) or (disc >= b * b)
        else:
            nonnegative = (-b >= 0) and (disc <= b * b)
        hits += int(nonnegative)
    return hits


def observed(p):
    from sympy import Rational
    from sympy.geometry import Ellipse, Point2D, Ray, intersection

    def number(value):
        return Rational(value) if isinstance(value, str) else value

    def point(xy):
        return Point2D(number(xy[0]), number(xy[1]))

    center = point(p.get("center", (0, 0)))
    ray = Ray(point(p["A"]), point(p["B"]))
    ellipse = Ellipse(center=center, hradius=number(p["h"]), vradius=number(p["v"]))
    return len(intersection(ray, ellipse))


def expected(p):
    return _ray_ellipse_hit_count(p)
