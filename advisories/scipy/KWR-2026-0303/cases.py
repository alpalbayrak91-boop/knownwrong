"""Bessel j0, y0, j1, jv(0/1), and yv(0) lose the large-x phase shift (gh-22705)."""
import math


def cases():
    return [
        ("j0 at x = 1/eps", True, {"func": "j0", "x": 1.0 / 2.220446049250313e-16}),
        ("j0 at x = 1e16", True, {"func": "j0", "x": 1e16}),
        ("j0 at negative x = -1e16", True, {"func": "j0", "x": -1e16}),
        ("y0 at x = 1e16", True, {"func": "y0", "x": 1e16}),
        ("j1 at x = 5e15", True, {"func": "j1", "x": 5e15}),
        ("jv(0, 1e16)", True, {"func": "jv0", "x": 1e16}),
        ("jv(1, 5e15)", True, {"func": "jv1", "x": 5e15}),
        ("yv(0, 1e16)", True, {"func": "yv0", "x": 1e16}),
        ("j0 below failure regime, x = 1", False, {"func": "j0", "x": 1.0}),
        ("y0 below failure regime, x = 5", False, {"func": "y0", "x": 5.0}),
        ("j1 below failure regime, x = -10", False, {"func": "j1", "x": -10.0}),
        ("jv(0, 1e8) below failure regime", False, {"func": "jv0", "x": 1e8}),
    ]


def observed(p):
    import scipy.special as sp

    fn, x = p["func"], p["x"]
    if fn == "j0":
        return float(sp.j0(x))
    if fn == "y0":
        return float(sp.y0(x))
    if fn == "j1":
        return float(sp.j1(x))
    if fn == "jv0":
        return float(sp.jv(0, x))
    if fn == "jv1":
        return float(sp.jv(1, x))
    return float(sp.yv(0, x))


def _j0_series(ax):
    terms = [1.0]
    for k in range(1, 60):
        terms.append(terms[-1] * (-0.25 * ax * ax) / (k * k))
    return math.fsum(terms)


def _j1_series(x):
    ax = abs(x)
    terms = [0.5 * ax]
    for k in range(1, 60):
        terms.append(terms[-1] * (-0.25 * ax * ax) / (k * (k + 1)))
    val = math.fsum(terms)
    return -val if x < 0.0 else val


def _y0_series(x):
    euler = 0.577215664901532860606512090082402431
    j0v = _j0_series(x)
    term = 1.0
    h = 0.0
    s_terms = []
    for k in range(1, 60):
        term *= (-0.25 * x * x) / (k * k)
        h += 1.0 / k
        s_terms.append(term * h)
    return (2.0 / math.pi) * ((math.log(0.5 * x) + euler) * j0v - math.fsum(s_terms))


def expected(p):
    fn, x = p["func"], p["x"]
    ax = abs(x)
    if ax <= 10.0:
        if fn in ("j0", "jv0"):
            return _j0_series(ax)
        if fn in ("j1", "jv1"):
            return _j1_series(x)
        return _y0_series(x)

    # Leading large-|x| asymptotics with phase shifts expanded analytically:
    # J0(x) ~ sqrt(1/(pi*|x|)) * (cos(|x|) + sin(|x|))
    # Y0(x) ~ sqrt(1/(pi*x))   * (sin(x)   - cos(x))
    # J1(x) ~ sign(x) * sqrt(1/(pi*|x|)) * (sin(|x|) - cos(|x|))
    scale = math.sqrt(1.0 / (math.pi * ax))
    if fn in ("j0", "jv0"):
        return scale * (math.cos(ax) + math.sin(ax))
    if fn in ("y0", "yv0"):
        return scale * (math.sin(x) - math.cos(x))
    val = scale * (math.sin(ax) - math.cos(ax))
    return -val if x < 0.0 else val


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-300)
