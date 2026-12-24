"""scipy.stats.binom.isf saturates at n when 1.0 - q rounds to 1.0 (q <= 2**-54)."""
import math


def cases():
    return [
        ("issue example: q=1e-20, mean 0.4", True, {"q": 1e-20, "n": 10000, "p": 4e-5}),
        ("exact cutoff: q=2**-54", True, {"q": 2.0 ** -54, "n": 10000, "p": 4e-5}),
        ("tiny q, mean 0.5", True, {"q": 1e-25, "n": 5000, "p": 1e-4}),
        ("tiny q, moderate p=0.1", True, {"q": 1e-20, "n": 100, "p": 0.1}),
        ("just above cutoff: nextafter(2**-54, 1.0)", False, {"q": math.nextafter(2.0 ** -54, 1.0), "n": 10000, "p": 4e-5}),
        ("small but representable: q=1e-16", False, {"q": 1e-16, "n": 10000, "p": 4e-5}),
        ("moderate q, same n and p", False, {"q": 1e-3, "n": 10000, "p": 4e-5}),
        ("tiny q, but the correct quantile is n", False, {"q": 1e-20, "n": 100, "p": 0.99}),
    ]


def observed(p):
    from scipy.stats import binom
    return int(binom.isf(p["q"], p["n"], p["p"]))


def expected(p):
    q, n, prob = p["q"], p["n"], p["p"]
    log_p = math.log(prob)
    log_1mp = math.log1p(-prob)
    log_nfact = math.lgamma(n + 1)
    mean = n * prob

    def sf(k):
        total = 0.0
        for j in range(k + 1, n + 1):
            log_term = (log_nfact - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                        + j * log_p + (n - j) * log_1mp)
            if log_term < -745.0:
                if j > mean:
                    break
                continue
            total += math.exp(log_term)
        return total

    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if sf(mid) <= q:
            hi = mid
        else:
            lo = mid + 1
    return lo
