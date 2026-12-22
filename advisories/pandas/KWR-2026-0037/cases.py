"""pandas Series.kurt returns 0.0 for low-variance data because of a fixed 1e-14 tolerance on (n-2)*(n-3)*m2**2."""


def cases():
    # The old code zeroes the result when (n - 2) * (n - 3) * m2**2 < 1e-14,
    # where m2 = sum((x - mean)**2).  For 28 zeros plus -a and +a: m2 = 2*a**2.
    #   a = 1e-7  -> 28*27*(2e-14)**2 = 3.0e-26  < 1e-14  -> buggy
    #   a = 1e-3  -> 28*27*(2e-6)**2  = 3.0e-9   > 1e-14  -> fine
    low = [0.0] * 28 + [-1e-7, 1e-7]
    low2 = [0.0] * 18 + [-2e-7, 2e-7]              # 18*17*(8e-14)**2 = 2.0e-25 -> buggy
    low3 = [1.0] * 28 + [1.0 - 1e-7, 1.0 + 1e-7]   # same m2, shifted mean -> buggy
    ok = [0.0] * 28 + [-1e-3, 1e-3]
    ok2 = [0.0] * 18 + [-1e-4, 1e-4]               # 18*17*(2e-8)**2 = 1.2e-13 -> fine
    ok3 = [1.0] * 28 + [1.0 - 1e-3, 1.0 + 1e-3]    # shifted mean, normal scale -> fine
    return [
        ("tiny m2, 30 points", True, {"values": low}),
        ("tiny m2, 20 points", True, {"values": low2}),
        ("tiny m2, shifted mean", True, {"values": low3}),
        ("m2 above tolerance, 30 points", False, {"values": ok}),
        ("m2 above tolerance, 20 points", False, {"values": ok2}),
        ("m2 above tolerance, shifted mean", False, {"values": ok3}),
    ]


def observed(p):
    import pandas as pd
    return float(pd.Series(p["values"]).kurt())


def expected(p):
    # pandas' Series.kurt is the standard unbiased (Fisher) kurtosis estimator:
    #   G2 = ((n+1)*n / ((n-1)*(n-2)*(n-3))) * sum((x - mean)^4) / s^4
    #         - 3*(n-1)^2 / ((n-2)*(n-3))
    # where s^2 = sum((x - mean)^2) / (n-1) is the unbiased sample variance.
    # (pandas docs: "Return unbiased kurtosis over requested axis ... normalized by N-1".)
    # Kurtosis is scale invariant, so the tiny magnitudes do not matter here.
    x = p["values"]
    n = len(x)
    mean = sum(x) / n
    m2 = sum((v - mean) ** 2 for v in x)
    m4 = sum((v - mean) ** 4 for v in x)
    s2 = m2 / (n - 1)
    g2 = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))) * (m4 / (s2 * s2))
    g2 -= 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return g2
