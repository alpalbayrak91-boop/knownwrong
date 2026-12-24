"""scipy.special.nctdtr returns Phi(-nc) when cumtnc beta terms fall below 1e-10 (gh-8344)."""
import math


def cases():
    return [
        ("df=3000, nc=3, x=0.01", True, {"df": 3000.0, "nc": 3.0, "x": 0.01}),
        ("df=3000, nc=3, x=-0.01", True, {"df": 3000.0, "nc": 3.0, "x": -0.01}),
        ("small df=10, nc=3, x=0.1", True, {"df": 10.0, "nc": 3.0, "x": 0.1}),
        ("df=100, nc=4, x=0.5", True, {"df": 100.0, "nc": 4.0, "x": 0.5}),
        ("df=3000, nc=0, x=0.01", False, {"df": 3000.0, "nc": 0.0, "x": 0.01}),
        ("df=3000, nc=3, x=0.0", False, {"df": 3000.0, "nc": 3.0, "x": 0.0}),
        ("df=100, nc=3, x=0.2 (just above cutoff)", False, {"df": 100.0, "nc": 3.0, "x": 0.2}),
        ("df=3000, nc=3, x=5", False, {"df": 3000.0, "nc": 3.0, "x": 5.0}),
    ]


def observed(p):
    from scipy.special import nctdtr
    return float(nctdtr(p["df"], p["nc"], p["x"]))


def expected(p):
    # Noncentral t CDF: P(T <= x) = E[Phi(x * sqrt(V/df) - nc)] for V ~ chi^2_df.
    # Integrate over u = sqrt(V/df) on the support around u = 1 using a midpoint rule.
    df, nc, x = p["df"], p["nc"], p["x"]
    if x == 0.0:
        return 0.5 * math.erfc(nc / math.sqrt(2.0))
    log_norm = -0.5 * df * math.log(2.0) - math.lgamma(0.5 * df)
    ulo = max(0.0, 1.0 - 10.0 / math.sqrt(df))
    uhi = 1.0 + 12.0 / math.sqrt(df)
    n = 4000
    du = (uhi - ulo) / n
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    total = 0.0
    for i in range(n):
        u = ulo + (i + 0.5) * du
        v = df * u * u
        log_pdf = log_norm + (0.5 * df - 1.0) * math.log(v) - 0.5 * v
        pdf = math.exp(log_pdf) * 2.0 * df * u
        cdf_cond = 0.5 * math.erfc((nc - x * u) * inv_sqrt2)
        total += pdf * cdf_cond * du
    return total


def same(a, b):
    # Compare both lower and upper tails so upper-tail errors near 1.0 are caught.
    return (
        math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-6)
        and math.isclose(1.0 - a, 1.0 - b, rel_tol=1e-3, abs_tol=1e-6)
    )
