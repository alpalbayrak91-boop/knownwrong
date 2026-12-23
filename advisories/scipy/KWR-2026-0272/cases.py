"""scipy.stats.binom.isf saturates at n when the upper tail is extremely small."""
import math


def cases():
    return [
        ("issue example: q=1e-20, mean 0.4", True, {"q": 1e-20, "n": 10000, "p": 4e-5}),
        ("tiny q, mean 0.5", True, {"q": 1e-25, "n": 5000, "p": 1e-4}),
        ("tiny q, mean 0.4", True, {"q": 1e-30, "n": 20000, "p": 2e-5}),
        ("tiny q, mean 0.5, larger n", True, {"q": 1e-35, "n": 50000, "p": 1e-5}),
        ("small but representable upper tail", False, {"q": 1e-8, "n": 10000, "p": 4e-5}),
        ("moderate q, same n and p", False, {"q": 1e-3, "n": 10000, "p": 4e-5}),
        ("tiny q, but the correct quantile is n", False, {"q": 1e-20, "n": 100, "p": 0.99}),
    ]


def observed(p):
    from scipy.stats import binom
    return int(binom.isf(p["q"], p["n"], p["p"]))


def expected(p):
    # SciPy's discrete inverse-survival rule: isf(q) is the smallest integer k
    # such that sf(k) = P(X > k) <= q. Compute that tail directly as a finite
    # sum of binomial probabilities in log space, avoiding tail underflow.
    q, n, prob = p["q"], p["n"], p["p"]
    log_p = math.log(prob)
    log_1mp = math.log1p(-prob)
    log_nfact = math.lgamma(n + 1)

    def sf(k):
        total = 0.0
        for j in range(k + 1, n + 1):
            log_term = (log_nfact - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                        + j * log_p + (n - j) * log_1mp)
            total += math.exp(log_term)
        return total

    # sf(k) decreases with k, and sf(n) is zero, so binary search is valid.
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if sf(mid) <= q:
            hi = mid
        else:
            lo = mid + 1
    return lo
