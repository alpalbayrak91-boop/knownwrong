"""Affected scipy.stats.hypergeom moments wrap n*N and M modulo 2**32 (gh-18511)."""


def cases():
    return [
        ("mean, issue example: n*N = 4.44e9", True, {"func": "mean", "M": 390000, "n": 370000, "N": 12000}),
        ("mean, n*N = 2**32 exact wrap to 0", True, {"func": "mean", "M": 100000, "n": 65536, "N": 65536}),
        ("stats(moments='mv'), n*N = 8e9", True, {"func": "stats", "M": 500000, "n": 400000, "N": 20000}),
        ("moment(1), n*N = 4.5e10", True, {"func": "moment", "M": 1000000, "n": 900000, "N": 50000}),
        ("moment(2), n*N = 4.44e9", True, {"func": "moment2", "M": 390000, "n": 370000, "N": 12000}),
        ("mean, M > 2**32 while n*N < 2**32", True, {"func": "mean", "M": 4294977296, "n": 1000, "N": 1000}),
        ("var, M > 2**32 while n*N < 2**32", True, {"func": "var", "M": 4294977296, "n": 1000, "N": 1000}),
        ("mean, 2**31 <= M < 2**32 fits unsigned 32-bit", False, {"func": "mean", "M": 3000000000, "n": 1000, "N": 1000}),
        ("var, n*N >= 2**32 but M < 2**32", False, {"func": "var", "M": 390000, "n": 370000, "N": 12000}),
        ("mean, product just below 2**32", False, {"func": "mean", "M": 100000, "n": 65535, "N": 65535}),
    ]


def observed(p):
    from scipy.stats import hypergeom

    func = p["func"]
    if func == "mean":
        return float(hypergeom.mean(p["M"], p["n"], p["N"]))
    if func == "stats":
        return float(hypergeom.stats(p["M"], p["n"], p["N"], moments="mv")[0])
    if func == "moment2":
        return float(hypergeom.moment(2, p["M"], p["n"], p["N"]))
    if func == "var":
        return float(hypergeom.var(p["M"], p["n"], p["N"]))
    return float(hypergeom.moment(1, p["M"], p["n"], p["N"]))


def expected(p):
    M, n, N = float(p["M"]), float(p["n"]), float(p["N"])
    mean = (n / M) * N
    var = N * (n / M) * ((M - n) / M) * ((M - N) / (M - 1.0))
    if p["func"] == "var":
        return var
    if p["func"] == "moment2":
        return var + mean * mean
    return mean
