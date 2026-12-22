"""scipy.special.nctdtr returns the CDF at x=0 for small nonzero x when df is large and nc is nonzero."""
import math


def cases():
    return [
        ("df=3000, nc=3, x=0.01", True, {"df": 3000.0, "nc": 3.0, "x": 0.01}),
        ("df=3000, nc=3, x=-0.01", True, {"df": 3000.0, "nc": 3.0, "x": -0.01}),
        ("df=5000, nc=2, x=-0.005", True, {"df": 5000.0, "nc": 2.0, "x": -0.005}),
        ("df=3000, nc=0, x=0.01", False, {"df": 3000.0, "nc": 0.0, "x": 0.01}),
        ("df=3000, nc=3, x=0.0", False, {"df": 3000.0, "nc": 3.0, "x": 0.0}),
        ("df=3000, nc=3, x=5", False, {"df": 3000.0, "nc": 3.0, "x": 5.0}),
    ]


def observed(p):
    from scipy.special import nctdtr
    return float(nctdtr(p["df"], p["nc"], p["x"]))


def expected(p):
    # Noncentral t CDF: P(T <= x) = P(Z - nc <= x * sqrt(V / df)) where Z ~ N(0,1)
    # and V ~ chi^2_df are independent. Condition on V = v, then
    #   P(T <= x | v) = Phi(x * sqrt(v/df) - nc).
    # Integrate over the chi-square density with a fine midpoint rule on a
    # transformed variable u = sqrt(v/df) so the integrand is smooth.
    df, nc, x = p["df"], p["nc"], p["x"]
    # chi^2_df density for v = df * u^2, dv = 2 df u du
    # f(v) dv = v^(df/2-1) e^(-v/2) / (2^(df/2) Gamma(df/2)) dv
    # Use log-gamma to avoid overflow for large df.
    log_norm = -0.5 * df * math.log(2.0) - math.lgamma(0.5 * df)
    # Integrate u from 0 to ~ 1 + 12/sqrt(df) (chi-square mass is concentrated near 1)
    umax = 1.0 + 12.0 / math.sqrt(df)
    n = 20000
    du = umax / n
    total = 0.0
    for i in range(n):
        u = (i + 0.5) * du
        v = df * u * u
        log_pdf = log_norm + (0.5 * df - 1.0) * math.log(v) - 0.5 * v
        pdf = math.exp(log_pdf) * 2.0 * df * u
        cdf_cond = 0.5 * (1.0 + math.erf((x * u - nc) / math.sqrt(2.0)))
        total += pdf * cdf_cond * du
    return total
