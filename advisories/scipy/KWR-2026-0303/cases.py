"""Bessel j0, y0, j1, jn(0/1), yn(0), jv(0/1), and yv(0) lose phase accuracy at large |x| (gh-22705)."""
import math


def cases():
    return [
        ("j0 at x = 2**52", True, {"func": "j0", "x": 4503599627370496.0}),
        ("j0 at x = 1e16", True, {"func": "j0", "x": 1e16}),
        ("j0 at negative x = -1e16", True, {"func": "j0", "x": -1e16}),
        ("y0 at x = 1e16", True, {"func": "y0", "x": 1e16}),
        ("j1 at x = 5e15", True, {"func": "j1", "x": 5e15}),
        ("jv(0, 2.6e15) above 2**51", True, {"func": "jv0", "x": 2.6e15}),
        ("jv(1, 2.6e15) above 2**51", True, {"func": "jv1", "x": 2.6e15}),
        ("yv(0, 3e15) above 2**51", True, {"func": "yv0", "x": 3e15}),
        ("jn(0, 3e15) above 2**51", True, {"func": "jn0", "x": 3e15}),
        ("yn(0, 1e16)", True, {"func": "yn0", "x": 1e16}),
        ("j0 at moderate x = 250", False, {"func": "j0", "x": 250.0}),
        ("y0 at moderate x = 214.2", False, {"func": "y0", "x": 214.2}),
        ("j1 at negative x = -383.3", False, {"func": "j1", "x": -383.3}),
        ("jv(0, 2e15) just below 2**51", False, {"func": "jv0", "x": 2e15}),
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
    if fn == "jn0":
        return float(sp.jn(0, x))
    if fn == "jn1":
        return float(sp.jn(1, x))
    if fn == "yn0":
        return float(sp.yn(0, x))
    return float(sp.yv(0, x))


def _j0_series(ax):
    terms = [1.0]
    for k in range(1, 75):
        terms.append(terms[-1] * (-0.25 * ax * ax) / (k * k))
    return math.fsum(terms)


def _j1_series(x):
    ax = abs(x)
    terms = [0.5 * ax]
    for k in range(1, 75):
        terms.append(terms[-1] * (-0.25 * ax * ax) / (k * (k + 1)))
    val = math.fsum(terms)
    return -val if x < 0.0 else val


def _y0_series(x):
    euler = 0.577215664901532860606512090082402431
    j0v = _j0_series(x)
    term = 1.0
    h = 0.0
    s_terms = []
    for k in range(1, 75):
        term *= (-0.25 * x * x) / (k * k)
        h += 1.0 / k
        s_terms.append(term * h)
    return (2.0 / math.pi) * ((math.log(0.5 * x) + euler) * j0v - math.fsum(s_terms))


def _hankel_pq(nu, ax):
    mu = 4.0 * nu * nu
    p_sum = 1.0
    q_sum = 0.0
    term = 1.0
    for m in range(1, 10):
        term *= (mu - (2 * m - 1) ** 2) / (m * 8.0 * ax)
        if m % 2 == 1:
            q_sum += (1.0 if (m // 2) % 2 == 0 else -1.0) * term
        else:
            p_sum += (1.0 if (m // 2) % 2 == 0 else -1.0) * term
    return p_sum, q_sum


def expected(p):
    fn, x = p["func"], p["x"]
    ax = abs(x)
    if ax <= 14.0:
        if fn in ("j0", "jv0", "jn0"):
            return _j0_series(ax)
        if fn in ("j1", "jv1", "jn1"):
            return _j1_series(x)
        return _y0_series(x)

    scale = math.sqrt(1.0 / (math.pi * ax))
    ca, sa = math.cos(ax), math.sin(ax)
    if fn in ("j0", "jv0", "jn0"):
        pv, qv = _hankel_pq(0.0, ax)
        return scale * (pv * (ca + sa) - qv * (sa - ca))
    if fn in ("y0", "yv0", "yn0"):
        pv, qv = _hankel_pq(0.0, ax)
        return scale * (pv * (sa - ca) + qv * (ca + sa))
    pv, qv = _hankel_pq(1.0, ax)
    val = scale * (pv * (sa - ca) + qv * (ca + sa))
    return -val if x < 0.0 else val


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-300)
