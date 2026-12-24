"""fdtri, f.ppf, and f.isf lose accuracy in extreme tails for small/large df pairs."""
import math


def cases():
    return [
        ("reported example, upper-tail 5e-8", True,
         {"dfn": 1, "dfd": 50000, "p": 1.0 - 5e-8, "func": "fdtri"}),
        ("stats.f.ppf, upper-tail 1e-7", True,
         {"dfn": 1, "dfd": 50000, "p": 1.0 - 1e-7, "func": "ppf"}),
        ("stats.f.isf, upper-tail 5e-8", True,
         {"dfn": 1, "dfd": 50000, "p": 1.0 - 5e-8, "func": "isf"}),
        ("dfn=2, dfd=50000, upper-tail 5e-8", True,
         {"dfn": 2, "dfd": 50000, "p": 1.0 - 5e-8, "func": "fdtri"}),
        ("lower tail with swapped df (50000, 1, 5e-8)", True,
         {"dfn": 50000, "dfd": 1, "p": 5e-8, "func": "fdtri"}),
        ("upper-tail 1e-6 (just outside)", False,
         {"dfn": 1, "dfd": 50000, "p": 1.0 - 1e-6, "func": "fdtri"}),
        ("dfd=20000 (just below threshold)", False,
         {"dfn": 1, "dfd": 20000, "p": 1.0 - 5e-8, "func": "fdtri"}),
        ("ordinary 99th percentile", False,
         {"dfn": 1, "dfd": 50000, "p": 0.99, "func": "fdtri"}),
    ]


def observed(p):
    from scipy.special import fdtri
    from scipy.stats import f

    fn = p.get("func", "fdtri")
    if fn == "ppf":
        return float(f.ppf(p["p"], p["dfn"], p["dfd"]))
    if fn == "isf":
        return float(f.isf(1.0 - p["p"], p["dfn"], p["dfd"]))
    return float(fdtri(p["dfn"], p["dfd"], p["p"]))


def same(a, b):
    # Cephes and Boost implementations differ by up to ~1e-8 on normal extreme-tail
    # quantiles (and 1.0 - p loses digits when p is near 1), whereas affected calls
    # are off by orders of magnitude.
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-12)


def beta_fraction(a, b, x):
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
    # Invert the F CDF I_y(dfn/2, dfd/2) directly in the smaller tail by bisection
    # (for p > 0.5, invert the survival function I_z(dfd/2, dfn/2) = 1 - p).
    dfn, dfd = float(p["dfn"]), float(p["dfd"])
    prob = float(p["p"])
    if prob > 0.5:
        target = 1.0 - prob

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

    target = prob

    def cdf(x):
        y = dfn * x / (dfn * x + dfd)
        return regularized_beta(y, dfn / 2.0, dfd / 2.0)

    hi = 1.0
    while cdf(hi) < target:
        hi *= 2.0
    lo = 0.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if cdf(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
