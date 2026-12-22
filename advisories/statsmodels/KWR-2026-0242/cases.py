"""Scalar zero-cell correction also changes studies that have no zero cells."""
import math


def cases():
    mixed = {"a": [3.0, 9.0], "na": [72.0, 45.0],
             "c": [0.0, 1.0], "nc": [68.0, 15.0],
             "zero_correction": 0.5}
    nonzero = {"a": [3.0, 9.0], "na": [72.0, 45.0],
               "c": [2.0, 1.0], "nc": [68.0, 15.0],
               "zero_correction": 0.5}
    return [
        ("odds-ratio, mixed zero/nonzero batch", True,
         dict(mixed, statistic="odds-ratio")),
        ("risk-ratio, mixed zero/nonzero batch", True,
         dict(mixed, statistic="risk-ratio")),
        ("diff, mixed zero/nonzero batch", True,
         dict(mixed, statistic="diff")),
        ("odds-ratio, correction with no zero cells", True,
         dict(nonzero, statistic="odds-ratio")),
        ("odds-ratio, only the zero-cell study", False,
         {"a": [3.0], "na": [72.0], "c": [0.0], "nc": [68.0],
          "statistic": "odds-ratio", "zero_correction": 0.5}),
        ("diff, only the zero-cell study", False,
         {"a": [3.0], "na": [72.0], "c": [0.0], "nc": [68.0],
          "statistic": "diff", "zero_correction": 0.5}),
        ("odds-ratio, no correction and no zero cells", False,
         dict(nonzero, statistic="odds-ratio", zero_correction=None)),
    ]


def expected(p):
    # Documented rule: the "correction applies only when a sample has a zero".
    # A scalar correction adds zc to every cell of such a study, and therefore
    # adds 2*zc to each arm total. Studies without zero cells keep raw counts.
    out = []
    for a, na, c, nc in zip(p["a"], p["na"], p["c"], p["nc"]):
        b, d = na - a, nc - c
        zc = p["zero_correction"]
        if zc is not None and min(a, b, c, d) == 0:
            a, c = a + zc, c + zc
            na, nc = na + 2 * zc, nc + 2 * zc
            b, d = na - a, nc - c

        if p["statistic"] == "odds-ratio":
            out.append(math.log(a * d / (b * c)))
        elif p["statistic"] == "risk-ratio":
            out.append(math.log((a / na) / (c / nc)))
        else:  # risk difference
            out.append(a / na - c / nc)
    return out


def observed(p):
    import numpy as np
    from statsmodels.stats.meta_analysis import effectsize_2proportions
    effect = effectsize_2proportions(
        np.array(p["a"]), np.array(p["na"]),
        np.array(p["c"]), np.array(p["nc"]),
        statistic=p["statistic"], zero_correction=p["zero_correction"],
    )[0]
    return [float(value) for value in effect]
