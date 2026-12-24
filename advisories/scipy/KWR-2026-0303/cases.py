"""scipy.special.j0 (and jv(0, x) for |x| >= ~2.25e15) loses the large-x phase shift when x - pi/4 is rounded."""
import math


def cases():
    return [
        ("j0(1/eps)", True, {"func": "j0", "x": 1.0 / 2.220446049250313e-16}),
        ("j0(-1e16)", True, {"func": "j0", "x": -1e16}),
        ("j0(1e10)", True, {"func": "j0", "x": 1e10}),
        ("j0(1e18)", True, {"func": "j0", "x": 1e18}),
        ("jv(0, 1e16)", True, {"func": "jv", "x": 1e16}),
        ("j0(1.0)", False, {"func": "j0", "x": 1.0}),
        ("j0(-10.0)", False, {"func": "j0", "x": -10.0}),
        ("jv(0, 1e12)", False, {"func": "jv", "x": 1e12}),
    ]


def observed(p):
    from scipy.special import j0, jv
    if p.get("func") == "jv":
        return float(jv(0, p["x"]))
    return float(j0(p["x"]))


def expected(p):
    x = abs(p["x"])
    if x <= 10.0:
        terms = [1.0]
        for k in range(1, 60):
            terms.append(terms[-1] * (-0.25 * x * x) / (k * k))
        return math.fsum(terms)

    c = math.cos(x)
    s = math.sin(x)
    return math.sqrt(1.0 / (math.pi * x)) * ((c + s) + (s - c) / (8.0 * x))
