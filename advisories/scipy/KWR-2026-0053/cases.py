"""Affected scipy.stats.hypergeom releases wrap n*N and M modulo 2**32 (gh-18511)."""


def cases():
    return [
        ("issue example: n*N = 4.44e9", True, {"fn": "mean", "M": 390000, "n": 370000, "N": 12000}),
        ("n*N = 2**32 exactly", True, {"fn": "mean", "M": 100000, "n": 65536, "N": 65536}),
        ("stats('m') with n*N = 4.44e9", True, {"fn": "stats", "moments": "m", "M": 390000, "n": 370000, "N": 12000}),
        ("M > 2**32 - 1 with small n*N", True, {"fn": "mean", "M": 5000000000, "n": 1000, "N": 1000}),
        ("var with M > 2**32 - 1", True, {"fn": "var", "M": 5000000000, "n": 1000, "N": 1000}),
        ("small M, product fits", False, {"fn": "mean", "M": 50, "n": 20, "N": 10}),
        ("product just below 2**32", False, {"fn": "mean", "M": 100000, "n": 65535, "N": 65535}),
        ("stats('v') with overflowing n*N but M < 2**32", False, {"fn": "stats", "moments": "v", "M": 390000, "n": 370000, "N": 12000}),
        ("n=0 with M > 2**32 - 1", False, {"fn": "mean", "M": 5000000000, "n": 0, "N": 1000}),
    ]


def observed(p):
    from scipy.stats import hypergeom
    if p["fn"] == "mean":
        return float(hypergeom.mean(p["M"], p["n"], p["N"]))
    if p["fn"] == "stats":
        val = hypergeom.stats(p["M"], p["n"], p["N"], moments=p["moments"])
        if len(p["moments"]) == 1:
            return float(val)
        return [float(x) for x in val]
    return float(hypergeom.var(p["M"], p["n"], p["N"]))


def expected(p):
    M, n, N = p["M"], p["n"], p["N"]
    mean = n * N / M
    if p["fn"] == "mean":
        return mean
    var = n * N * (M - n) * (M - N) / (M * M * (M - 1))
    if p["fn"] == "var":
        return var
    if p["moments"] == "m":
        return mean
    if p["moments"] == "v":
        return var
    return [mean, var]
