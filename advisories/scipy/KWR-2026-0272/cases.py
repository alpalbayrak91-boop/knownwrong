"""scipy.stats.binom.isf saturates at n when 1.0 - q rounds to 1.0 in float64 (gh-22622)."""
import math


def cases():
    return [
        ("issue example: q=1e-20, mean 0.4", True, {"q": 1e-20, "n": 10000, "p": 4e-5}),
        ("tiny q, mean 0.5", True, {"q": 1e-25, "n": 5000, "p": 1e-4}),
        ("tiny q, mean 100 (large n*p also affected)", True, {"q": 1e-20, "n": 1000, "p": 0.1}),
        ("exact boundary q=2**-54", True, {"q": 2.0**-54, "n": 10000, "p": 4e-5}),
        ("just above boundary: 1.0 - q < 1.0", False, {"q": 1e-16, "n": 10000, "p": 4e-5}),
        ("small but representable upper tail", False, {"q": 1e-8, "n": 10000, "p": 4e-5}),
        ("tiny q, but the correct quantile is n (p**n > q)", False, {"q": 1e-20, "n": 100, "p": 0.99}),
    ]


def observed(p):
    from scipy.stats import binom
    return int(binom.isf(p["q"], p["n"], p["p"]))


def expected(p):
    # SciPy's discrete inverse-survival rule: isf(q) is the smallest integer k
    # such that sf(k) = P(X > k) <= q. Sum binomial probabilities in log space
    # from k+1 upward, stopping once past the mode and terms are negligible.
    q, n, prob = p["q"], p["n"], p["p"]
    log_p = math.log(prob)
    log_1mp = math.log1p(-prob)
    log_nfact = math.lgamma(n + 1)
    mode = int((n + 1) * prob)

    def sf(k):
        total = 0.0
        for j in range(k + 1, n + 1):
            log_term = (
                log_nfact - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                + j * log_p + (n - j) * log_1mp
            )
            term = math.exp(log_term)
            total += term
            if j > mode and total > 0.0 and term < total * 1e-17:
                break
        return total

    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if sf(mid) <= q:
            hi = mid
        else:
            lo = mid + 1
    return lo
