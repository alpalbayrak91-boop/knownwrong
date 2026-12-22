"""Weighted closest_observation breaks ties using input-index rather than expanded-rank parity."""
from fractions import Fraction


def cases():
    return [
        # At each triggering tie, ranks k and k+1 straddle a boundary after input
        # element i, and the parity of expanded index k-1 differs from that of i.
        ("tie k=2, i=0, parity flips", True,
         {"x": [1, 2], "w": [2, 2], "p": 0.625}),
        ("tie k=3, i=1, parity flips", True,
         {"x": [1, 2, 3], "w": [1, 2, 1], "p": 0.875}),
        ("tie k=4, i=2, parity flips", True,
         {"x": [1, 2, 3, 4], "w": [1, 1, 2, 2], "p": 0.75}),
        # An exact rank is not a tie.
        ("exact rank 2, no tie", False,
         {"x": [1, 2], "w": [2, 2], "p": 0.5}),
        # These ties also straddle boundaries, but the two indices have the same
        # parity, so using the input index accidentally gives the right answer.
        ("tie k=1, i=0, parity agrees", False,
         {"x": [1, 2], "w": [1, 3], "p": 0.375}),
        ("tie k=2, i=1, parity agrees", False,
         {"x": [1, 2, 3], "w": [1, 1, 2], "p": 0.625}),
    ]


def expected(p):
    # Documented rules: integer frequency weights are equivalent to repeated
    # observations, and at a closest_observation tie, "the observation with the
    # even rank (1-based) is chosen". Otherwise, use the nearest observation.
    sample = []
    for value, count in zip(p["x"], p["w"]):
        sample.extend([value] * count)

    # Fraction makes exact-half detection independent of binary floating point.
    r = Fraction(str(p["p"])) * len(sample)
    lower = r.numerator // r.denominator
    fraction = r - lower
    if fraction < Fraction(1, 2):
        rank = lower
    elif fraction > Fraction(1, 2):
        rank = lower + 1
    else:
        rank = lower if lower % 2 == 0 else lower + 1

    rank = max(1, min(rank, len(sample)))
    return float(sample[rank - 1])


def observed(p):
    from scipy.stats import quantile
    return float(quantile(p["x"], p["p"], method="closest_observation",
                          weights=p["w"]))
