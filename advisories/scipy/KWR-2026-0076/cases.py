"""scipy.special.nctdtr returns the CDF at x=0 for small nonzero x whenever nc is nonzero (gh-8344)."""
import math


def cases():
    return [
        ("df=3000, nc=3, x=0.01", True, {"df": 3000.0, "nc": 3.0, "x": 0.01}),
        ("df=3000, nc=3, x=-0.01", True, {"df": 3000.0, "nc": 3.0, "x": -0.01}),
        ("df=5000, nc=2, x=-0.005", True, {"df": 5000.0, "nc": 2.0, "x": -0.005}),
        ("df=1, nc=3, x=0.01", True, {"df": 1.0, "nc": 3.0, "x": 0.01}),
        ("df=100, nc=-3, x=0.01", True, {"df": 100.0, "nc": -3.0, "x": 0.01}),
        ("df=3000, nc=0, x=0.01", False, {"df": 3000.0, "nc": 0.0, "x": 0.01}),
        ("df=3000, nc=3, x=0.0", False, {"df": 3000.0, "nc": 3.0, "x": 0.0}),
        ("df=3000, nc=3, x=5", False, {"df": 3000.0, "nc": 3.0, "x": 5.0}),
    ]


def observed(p):
    from scipy.special import nctdtr
    return float(nctdtr(p["df"], p["nc"], p["x"]))


def expected(p):
    df, nc, x = p["df"], p["nc"], p["x"]
    if x == 0.0:
        return 0.5 * (1.0 + math.erf(-nc / math.sqrt(2.0)))
    log_c = math.log(4.0) + 0.5 * df * math.log(0.5 * df) - math.lgamma(0.5 * df)
    w0 = max(0.0, 1.0 - 10.0 / math.sqrt(df)) ** 0.5
    wmax = (1.0 + 12.0 / math.sqrt(df)) ** 0.5
    n = 2000
    dw = (wmax - w0) / n
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def integrand(w):
        if w <= 0.0:
            return 0.0
        u = w * w
        v = df * u * u
        log_pdf = log_c + (2.0 * df - 1.0) * math.log(w) - 0.5 * v
        if log_pdf < -740.0:
            return 0.0
        return math.exp(log_pdf) * 0.5 * (1.0 + math.erf((x * u - nc) * inv_sqrt2))

    total = integrand(w0) + integrand(wmax)
    for i in range(1, n):
        total += (4.0 if i % 2 else 2.0) * integrand(w0 + i * dw)
    return total * dw / 3.0


def same(a, b):
    # Fortran cumtnc.f has ~1e-8 noise for small df and nonzero nc outside the
    # flat plateau; the snap-to-x=0 defect produces errors of 1e-5 to 1e-1.
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-300)
