"""Affected scipy.stats.hypergeom mean/stats/moment(1) releases wrap n*N modulo 2**32 (gh-18511)."""


def cases():
    return [
        ("mean, issue example: n*N = 4.44e9", True, {"func": "mean", "M": 390000, "n": 370000, "N": 12000}),
        ("mean, n*N = 2**32 exact wrap to 0", True, {"func": "mean", "M": 100000, "n": 65536, "N": 65536}),
        ("stats(moments='mv'), n*N = 8e9", True, {"func": "stats", "M": 500000, "n": 400000, "N": 20000}),
        ("moment(1), n*N = 4.5e10", True, {"func": "moment", "M": 1000000, "n": 900000, "N": 50000}),
        ("mean, small M, product fits", False, {"func": "mean", "M": 50, "n": 20, "N": 10}),
        ("mean, large M but small n, product fits", False, {"func": "mean", "M": 390000, "n": 12, "N": 12000}),
        ("mean, product just below 2**32", False, {"func": "mean", "M": 100000, "n": 65535, "N": 65535}),
        ("stats(moments='mv'), product just below 2**32", False, {"func": "stats", "M": 100000, "n": 65535, "N": 65535}),
    ]


def observed(p):
    from scipy.stats import hypergeom

    func = p["func"]
    if func == "mean":
        return float(hypergeom.mean(p["M"], p["n"], p["N"]))
    if func == "stats":
        return float(hypergeom.stats(p["M"], p["n"], p["N"], moments="mv")[0])
    return float(hypergeom.moment(1, p["M"], p["n"], p["N"]))


def expected(p):
    # The documented hypergeometric mean is N * n / M for N draws from a
    # population of M containing n successes.
    return p["n"] * p["N"] / p["M"]
