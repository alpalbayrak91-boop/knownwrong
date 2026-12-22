"""scipy.special.assoc_legendre_p(norm=True) omits its normalization factor at x = ±1."""
import math


def cases():
    return [
        ("n=2, m=0, x=1", True, {"n": 2, "m": 0, "x": 1.0, "norm": True}),
        ("n=2, m=0, x=-1", True, {"n": 2, "m": 0, "x": -1.0, "norm": True}),
        ("n=3, m=0, x=1", True, {"n": 3, "m": 0, "x": 1.0, "norm": True}),
        ("n=4, m=0, x=-1", True, {"n": 4, "m": 0, "x": -1.0, "norm": True}),
        ("n=2, m=0, interior x=0.5", False, {"n": 2, "m": 0, "x": 0.5, "norm": True}),
        ("n=3, m=0, interior x=-0.5", False, {"n": 3, "m": 0, "x": -0.5, "norm": True}),
        ("n=2, m=0, x=1, norm=False", False, {"n": 2, "m": 0, "x": 1.0, "norm": False}),
    ]


def expected(p):
    # Documented rule for norm=True:
    #   Pbar_n^m(x) = sqrt((2*n+1)/2 * (n-m)!/(n+m)!) * P_n^m(x).
    # Every case has m=0, so P_n^0 is the ordinary Legendre polynomial P_n
    # and the normalization factor reduces to sqrt((2*n+1)/2).
    n, x = p["n"], p["x"]

    # Three-term recurrence for the ordinary Legendre polynomials.
    previous, current = 1.0, x
    if n == 0:
        value = previous
    else:
        for k in range(2, n + 1):
            previous, current = current, ((2 * k - 1) * x * current - (k - 1) * previous) / k
        value = current

    if p["norm"]:
        value *= math.sqrt((2 * n + 1) / 2)
    return value


def observed(p):
    from scipy.special import assoc_legendre_p
    result = assoc_legendre_p(p["n"], p["m"], p["x"], diff_n=0, norm=p["norm"])
    return float(result[0])
