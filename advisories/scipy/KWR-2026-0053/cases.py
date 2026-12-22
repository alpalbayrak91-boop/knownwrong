"""Affected scipy.stats.hypergeom.mean releases wrap n*N modulo 2**32 (gh-18511)."""


def cases():
    return [
        ("issue example: n*N = 4.44e9", True, {"M": 390000, "n": 370000, "N": 12000}),
        ("n*N = 8e9", True, {"M": 500000, "n": 400000, "N": 20000}),
        ("n*N = 4.5e10", True, {"M": 1000000, "n": 900000, "N": 50000}),
        ("small M, product fits", False, {"M": 50, "n": 20, "N": 10}),
        ("moderate M, product fits", False, {"M": 1000, "n": 400, "N": 100}),
        ("large M but small n, product fits", False, {"M": 390000, "n": 12, "N": 12000}),
        ("product just below 2**32", False, {"M": 100000, "n": 65535, "N": 65535}),
    ]


def observed(p):
    from scipy.stats import hypergeom
    return float(hypergeom.mean(p["M"], p["n"], p["N"]))


def expected(p):
    # The documented hypergeometric mean is "N*n/M" for N draws from a
    # population of M containing n successes. Python's integer product is
    # exact, so it does not reproduce the affected implementation's wraparound.
    return p["n"] * p["N"] / p["M"]
