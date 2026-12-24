"""Nonzero scalar or 'tac' zero_correction also changes studies that have no zero cells."""
import math


def cases():
    mixed = {"a": [3.0, 9.0], "na": [72.0, 45.0],
             "c": [0.0, 1.0], "nc": [68.0, 15.0],
             "zero_correction": 0.5}
    nonzero = {"a": [3.0, 9.0], "na": [72.0, 45.0],
               "c": [2.0, 1.0], "nc": [68.0, 15.0],
               "zero_correction": 0.5}
    return [
        ("odds-ratio, mixed zero/nonzero batch, zc=0.5", True,
         dict(mixed, statistic="odds-ratio")),
        ("risk-ratio, mixed zero/nonzero batch, zc=0.5", True,
         dict(mixed, statistic="risk-ratio")),
        ("diff, mixed zero/nonzero batch, zc=0.5", True,
         dict(mixed, statistic="diff")),
        ("arcsin, mixed zero/nonzero batch, zc=0.5", True,
         dict(mixed, statistic="arcsin")),
        ("odds-ratio, nonzero batch, zc='tac'", True,
         dict(nonzero, statistic="odds-ratio", zero_correction="tac")),
        ("diff, equal arm sizes, zc=0.5 (variance shifts)", True,
         {"a": [5.0], "na": [20.0], "c": [3.0], "nc": [20.0],
          "statistic": "diff", "zero_correction": 0.5}),
        ("odds-ratio, only the zero-cell study, zc=0.5", False,
         {"a": [3.0], "na": [72.0], "c": [0.0], "nc": [68.0],
          "statistic": "odds-ratio", "zero_correction": 0.5}),
        ("odds-ratio, only a==na study (b==0), zc=0.5", False,
         {"a": [10.0], "na": [10.0], "c": [3.0], "nc": [12.0],
          "statistic": "odds-ratio", "zero_correction": 0.5}),
        ("odds-ratio, nonzero with zc=None", False,
         dict(nonzero, statistic="odds-ratio", zero_correction=None)),
        ("odds-ratio, nonzero with zc=0.0", False,
         dict(nonzero, statistic="odds-ratio", zero_correction=0.0)),
        ("odds-ratio, nonzero with zc='clip'", False,
         dict(nonzero, statistic="odds-ratio", zero_correction="clip")),
    ]


def expected(p):
    out = []
    zc = p["zero_correction"]
    stat = p["statistic"]
    for a, na, c, nc in zip(p["a"], p["na"], p["c"], p["nc"]):
        b, d = na - a, nc - c
        has_zero = min(a, b, c, d) == 0
        if has_zero and zc not in (None, "clip", 0, 0.0):
            if zc == "tac":
                cc1 = nc / (na + nc)
                cc2 = na / (na + nc)
            else:
                cc1 = cc2 = float(zc)
            a, c = a + cc1, c + cc2
            na, nc = na + (cc1 + cc2), nc + (cc1 + cc2)
        p1, p2 = a / na, c / nc
        if zc == "clip":
            p1 = min(max(p1, 1e-6), 1.0 - 1e-6)
            p2 = min(max(p2, 1e-6), 1.0 - 1e-6)
        if stat == "diff":
            eff = p1 - p2
            var = p1 * (1.0 - p1) / na + p2 * (1.0 - p2) / nc
        elif stat == "risk-ratio":
            eff = math.log(p1) - math.log(p2)
            var = (1.0 - p1) / p1 / na + (1.0 - p2) / p2 / nc
        elif stat == "odds-ratio":
            eff = math.log(p1) - math.log(1.0 - p1) - math.log(p2) + math.log(1.0 - p2)
            var = 1.0 / (p1 * (1.0 - p1) * na) + 1.0 / (p2 * (1.0 - p2) * nc)
        else:
            eff = math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2))
            var = (1.0 / na + 1.0 / nc) / 4.0
        out.append([eff, var])
    return out


def observed(p):
    import numpy as np
    from statsmodels.stats.meta_analysis import effectsize_2proportions

    effect, var = effectsize_2proportions(
        np.array(p["a"], dtype=float),
        np.array(p["na"], dtype=float),
        np.array(p["c"], dtype=float),
        np.array(p["nc"], dtype=float),
        statistic=p["statistic"],
        zero_correction=p["zero_correction"],
    )
    return [[float(e), float(v)] for e, v in zip(effect, var)]


def same(a, b):
    if len(a) != len(b):
        return False
    for (e1, v1), (e2, v2) in zip(a, b):
        if not math.isclose(e1, e2, rel_tol=1e-9, abs_tol=1e-12):
            return False
        if not math.isclose(v1, v2, rel_tol=1e-9, abs_tol=1e-12):
            return False
    return True
