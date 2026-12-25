"""Weighted closest_observation breaks ties using input-index rather than expanded-rank parity."""
import math


def cases():
    return [
        ("tie k=2, i=0, parity flips", True,
         {"x": [1, 2], "w": [2, 2], "p": 0.625}),
        ("tie k=3, i=1, parity flips", True,
         {"x": [1, 2, 3], "w": [1, 2, 1], "p": 0.875}),
        ("decimal tie p=0.7, total=5, k=3, i=1, parity flips", True,
         {"x": [10, 20, 30], "w": [1, 2, 2], "p": 0.7}),
        ("float-typed integer weights, tie k=2, i=0, parity flips", True,
         {"x": [1, 2], "w": [2.0, 2.0], "p": 0.625}),
        ("unsorted input, tie k=2, i=0", True,
         {"x": [2, 1], "w": [2, 2], "p": 0.625}),
        ("zero weight ignored, tie k=2, i=0", True,
         {"x": [0, 1, 2], "w": [0, 2, 2], "p": 0.625}),
        ("exact rank 2, no tie", False,
         {"x": [1, 2], "w": [2, 2], "p": 0.5}),
        ("decimal tie p=0.3, total=5, k=1, i=0, parity agrees", False,
         {"x": [10, 20], "w": [1, 4], "p": 0.3}),
        ("tie k=1, i=0, parity agrees", False,
         {"x": [1, 2], "w": [1, 3], "p": 0.375}),
        ("tie k=2, i=1, parity agrees", False,
         {"x": [1, 2, 3], "w": [1, 1, 2], "p": 0.625}),
        ("duplicate x values shift i to 1, parity agrees", False,
         {"x": [1, 1, 2], "w": [1, 1, 2], "p": 0.625}),
    ]


def expected(p):
    # Documented rules: integer frequency weights are equivalent to repeated
    # observations, and at a closest_observation tie (jg = p * total - 0.5 exact integer),
    # "the observation with the even rank (1-based) is chosen".
    sample = []
    for value, count in sorted(zip(p["x"], p["w"]), key=lambda pair: pair[0]):
        c_int = int(count)
        if c_int > 0:
            sample.extend([float(value)] * c_int)

    total = len(sample)
    jg = float(p["p"]) * float(total) - 0.5
    if jg % 1.0 == 0.0 and 1.0 <= jg <= total - 1:
        k = int(jg)
        rank = k if (k % 2 == 0) else (k + 1)
    else:
        rank = int(math.floor(jg)) + 1

    rank = max(1, min(rank, total))
    return float(sample[rank - 1])


def observed(p):
    from scipy.stats import quantile
    return float(quantile(p["x"], p["p"], method="closest_observation",
                          weights=p["w"]))
