"""scipy.special.nctdtr stays flat at its x=0 value when central incomplete-beta terms sum below 1e-10 (gh-8344)."""
import math


def cases():
    return [
        ("df=3000, nc=3, x=0.01", True, {"df": 3000.0, "nc": 3.0, "x": 0.01}),
        ("df=3000, nc=3, x=-0.01", True, {"df": 3000.0, "nc": 3.0, "x": -0.01}),
        ("small df=10, nc=3, x=0.1", True, {"df": 10.0, "nc": 3.0, "x": 0.1}),
        ("fractional df=0.5, nc=3, x=0.05", True, {"df": 0.5, "nc": 3.0, "x": 0.05}),
        ("df=100, nc=-4, x=0.5", True, {"df": 100.0, "nc": -4.0, "x": 0.5}),
        ("df=3000, nc=0, x=0.01", False, {"df": 3000.0, "nc": 0.0, "x": 0.01}),
        ("df=3000, nc=3, x=0.0", False, {"df": 3000.0, "nc": 3.0, "x": 0.0}),
        ("df=100, nc=3, x=0.2 (above cutoff)", False, {"df": 100.0, "nc": 3.0, "x": 0.2}),
        ("df=1.2, nc=-4.0, x=1.4 (small df tail)", False, {"df": 1.2, "nc": -4.0, "x": 1.4}),
    ]


def observed(p):
    from scipy.special import nctdtr
    return float(nctdtr(p["df"], p["nc"], p["x"]))


def _reg_betainc(a, b, y):
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return 1.0
    if y > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_betainc(b, a, 1.0 - y)
    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(y) + b * math.log1p(-y)
    if ln_bt < -745.0:
        return 0.0
    bt = math.exp(ln_bt)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * y / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * y / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-300:
            d = 1e-300
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * y / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-300:
            d = 1e-300
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return bt * h / a


def expected(p):
    df, nc, x = float(p["df"]), float(p["nc"]), float(p["x"])
    if x == 0.0:
        return 0.5 * math.erfc(nc / math.sqrt(2.0))
    if x < 0.0:
        return 1.0 - expected({"df": df, "nc": -nc, "x": -x})

    base = 0.5 * math.erfc(nc / math.sqrt(2.0))
    y = (x * x) / (df + x * x)
    lam = 0.5 * nc * nc
    j0 = int(lam)

    def weights(j):
        if lam == 0.0:
            return (1.0 if j == 0 else 0.0), 0.0
        lp = -lam + j * math.log(lam) - math.lgamma(j + 1.0)
        pj = math.exp(lp) if lp > -745.0 else 0.0
        lq = -lam + (j + 0.5) * math.log(lam) - math.lgamma(j + 1.5)
        qj = (1.0 if nc >= 0.0 else -1.0) * (math.exp(lq) if lq > -745.0 else 0.0)
        if nc == 0.0:
            qj = 0.0
        return pj, qj

    half_df = 0.5 * df
    total = 0.0
    for j in range(j0, j0 + 400):
        pj, qj = weights(j)
        term = pj * _reg_betainc(j + 0.5, half_df, y) + qj * _reg_betainc(j + 1.0, half_df, y)
        total += term
        if j > j0 + 5 and abs(pj) + abs(qj) < 1e-16:
            break
    for j in range(j0 - 1, -1, -1):
        pj, qj = weights(j)
        term = pj * _reg_betainc(j + 0.5, half_df, y) + qj * _reg_betainc(j + 1.0, half_df, y)
        total += term
        if abs(pj) + abs(qj) < 1e-16:
            break
    res = base + 0.5 * total
    return min(1.0, max(0.0, res))


def same(a, b):
    return (
        math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-8)
        and math.isclose(1.0 - a, 1.0 - b, rel_tol=1e-4, abs_tol=1e-8)
    )
