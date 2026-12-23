"""fdtri loses accuracy in the extreme upper tail for dfn=1 and large dfd."""
import math


def cases():
    return [
        ("reported example, upper-tail probability about 5e-8", True,
         {"dfn": 1, "dfd": 50000, "p": 0.99999995}),
        ("upper-tail probability about 1e-8", True,
         {"dfn": 1, "dfd": 50000, "p": 0.99999999}),
        ("upper-tail probability about 1e-9", True,
         {"dfn": 1, "dfd": 50000, "p": 0.999999999}),
        ("less extreme upper-tail probability 1e-4", False,
         {"dfn": 1, "dfd": 50000, "p": 0.9999}),
        ("ordinary 99th percentile", False,
         {"dfn": 1, "dfd": 50000, "p": 0.99}),
        ("ordinary 90th percentile", False,
         {"dfn": 1, "dfd": 50000, "p": 0.9}),
    ]


def observed(p):
    from scipy.special import fdtri
    return float(fdtri(p["dfn"], p["dfd"], p["p"]))


def beta_fraction(a, b, x):
    # Modified-Lentz evaluation of the standard incomplete-beta continued fraction.
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def regularized_beta(x, a, b):
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_fraction(a, b, x) / a
    return 1.0 - front * beta_fraction(b, a, 1.0 - x) / b


def expected(p):
    # The documented F CDF is I_y(dfn/2, dfd/2), where
    # y = dfn*x/(dfn*x + dfd).  Equivalently, its survival function is
    # I_z(dfd/2, dfn/2) with z = dfd/(dfd + dfn*x).  Invert that identity
    # directly by bisection, evaluating the survival probability without
    # subtracting a CDF close to one.
    dfn, dfd = float(p["dfn"]), float(p["dfd"])
    target = 1.0 - p["p"]

    def survival(x):
        z = dfd / (dfd + dfn * x)
        return regularized_beta(z, dfd / 2.0, dfn / 2.0)

    lo, hi = 0.0, 1.0
    while survival(hi) > target:
        hi *= 2.0
    for _ in range(70):
        mid = (lo + hi) / 2.0
        if survival(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
