"""fdtri, stats.f.ppf, and stats.f.isf return a false plateau near dfd/(15*dfn) in the extreme upper tail."""
import math


def cases():
    return [
        ("fdtri, reported example (dfn=1, dfd=50000, q=5e-8)", True, {"func": "fdtri", "dfn": 1, "dfd": 50000, "q": 5e-8}),
        ("fdtri, dfn=1, dfd=23300, q=1e-7", True, {"func": "fdtri", "dfn": 1, "dfd": 23300, "q": 1e-7}),
        ("fdtri, dfn=2, dfd=50000, q=1e-8", True, {"func": "fdtri", "dfn": 2, "dfd": 50000, "q": 1e-8}),
        ("f.ppf, dfn=10, dfd=80000, q=1e-8", True, {"func": "f.ppf", "dfn": 10, "dfd": 80000, "q": 1e-8}),
        ("f.ppf, dfn=50, dfd=60000, q=5e-10", True, {"func": "f.ppf", "dfn": 50, "dfd": 60000, "q": 5e-10}),
        ("f.isf, dfn=1, dfd=100000, q=1e-9", True, {"func": "f.isf", "dfn": 1, "dfd": 100000, "q": 1e-9}),
        ("fdtri, dfn=1, dfd=50000, q=1e-6", False, {"func": "fdtri", "dfn": 1, "dfd": 50000, "q": 1e-6}),
        ("fdtri, dfn=1, dfd=20000, q=1e-7", False, {"func": "fdtri", "dfn": 1, "dfd": 20000, "q": 1e-7}),
        ("fdtri, dfn=10, dfd=50000, q=1e-4", False, {"func": "fdtri", "dfn": 10, "dfd": 50000, "q": 1e-4}),
        ("f.isf, dfn=1, dfd=50000, q=1e-2", False, {"func": "f.isf", "dfn": 1, "dfd": 50000, "q": 1e-2}),
    ]


def same(a, b):
    return math.isclose(a, b, rel_tol=2e-4, abs_tol=1e-12)


def observed(p):
    from scipy.special import fdtri
    from scipy.stats import f as f_dist

    func = p["func"]
    if func == "fdtri":
        return float(fdtri(p["dfn"], p["dfd"], 1.0 - p["q"]))
    if func == "f.ppf":
        return float(f_dist.ppf(1.0 - p["q"], p["dfn"], p["dfd"]))
    return float(f_dist.isf(p["q"], p["dfn"], p["dfd"]))


def beta_fraction(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 4000):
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


def regularized_beta(x, oneminusx, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0 or oneminusx <= 0.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(oneminusx)
    )
    if log_front < -745.0:
        return 0.0 if x < (a + 1.0) / (a + b + 2.0) else 1.0
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_fraction(a, b, x) / a
    return 1.0 - front * beta_fraction(b, a, oneminusx) / b


def expected(p):
    dfn, dfd = float(p["dfn"]), float(p["dfd"])
    target = 1.0 - (1.0 - p["q"])
    if target <= 0.0:
        target = p["q"]

    def survival(x):
        if x <= 0.0:
            return 1.0
        denom = dfd + dfn * x
        return regularized_beta(dfd / denom, (dfn * x) / denom, dfd / 2.0, dfn / 2.0)

    lo = 0.0
    hi = max(1.0, -2.0 * math.log(min(target, 0.5)) / max(dfn, 0.5))
    while survival(hi) > target:
        lo = hi
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if survival(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
