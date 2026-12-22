"""A float ellipse radius makes Sympy 1.12 discard a valid steep-ray crossing."""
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
        ("near miss: same exact ray, integer radii", False,
         {"A": exact_A, "B": exact_B, "h": 4, "v": 2}),
        ("near miss: same float ray, integer radii", False,
         {"A": (0.001, -1.0), "B": (0.0008, -1.7), "h": 4, "v": 2}),
        ("near miss: nearby vertical float ray", False,
         {"A": (0.001, -1.0), "B": (0.001, -1.7), "h": 4.0, "v": 2.0}),
    ]


def _ray_ellipse_hit_count(p):
    # Strings in payloads denote exact rational coordinates; Fraction(float)
    # likewise preserves the exact value supplied to Sympy.
    ax, ay = Fraction(p["A"][0]), Fraction(p["A"][1])
    bx, by = Fraction(p["B"][0]), Fraction(p["B"][1])
    h, v = Fraction(p["h"]), Fraction(p["v"])
    dx, dy = bx - ax, by - ay

    # A point on the ray is A + t*(B-A), t >= 0. Substitution into
    # x^2/h^2 + y^2/v^2 = 1 gives a*t^2 + b*t + c = 0.
    a = dx * dx / (h * h) + dy * dy / (v * v)
    b = 2 * (ax * dx / (h * h) + ay * dy / (v * v))
    c = ax * ax / (h * h) + ay * ay / (v * v) - 1
    disc = b * b - 4 * a * c
    if disc < 0:
        return 0
    if disc == 0:
        return int(-b >= 0)  # the single root is t = -b/(2*a), with a > 0

    # Count roots with t >= 0 without approximating sqrt(disc).
    hits = 0
    for sign in (1, -1):
        # t = (-b + sign*sqrt(disc))/(2*a), and a is positive.
        if sign == 1:
            nonnegative = (-b >= 0) or (disc >= b * b)
        else:
            nonnegative = (-b >= 0) and (disc <= b * b)
        hits += int(nonnegative)
    return hits


def observed(p):
    from sympy import Rational
    from sympy.geometry import Point2D, Ellipse, Ray, intersection

    def number(value):
        return Rational(value) if isinstance(value, str) else value

    def point(xy):
        return Point2D(number(xy[0]), number(xy[1]))

    ray = Ray(point(p["A"]), point(p["B"]))
    ellipse = Ellipse(center=Point2D(0, 0), hradius=p["h"], vradius=p["v"])
    return len(intersection(ray, ellipse))


def expected(p):
    # Sympy documents a ray through A and B as A + t*(B-A) with t >= 0.
    # Counting the nonnegative roots of its exact ellipse quadratic therefore
    # gives the number of intersection points, independently of Sympy's solver.
    return _ray_ellipse_hit_count(p)
