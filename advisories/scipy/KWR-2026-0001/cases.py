"""scipy.stats.pearson3 swaps its lower and upper tail when the skew is negative."""
import math


def cases():
    return [
        ("cdf, skew -2", True, {"x": 0.0, "skew": -2.0, "tail": "cdf"}),
        ("sf, skew -2", True, {"x": 0.0, "skew": -2.0, "tail": "sf"}),
        ("cdf, skew -1", True, {"x": -0.5, "skew": -1.0, "tail": "cdf"}),
        ("sf, skew -0.5", True, {"x": 0.5, "skew": -0.5, "tail": "sf"}),
        ("cdf, skew +2", False, {"x": 0.0, "skew": 2.0, "tail": "cdf"}),
        ("sf, skew +1", False, {"x": 0.5, "skew": 1.0, "tail": "sf"}),
        ("cdf, zero skew is the normal distribution", False, {"x": 0.3, "skew": 0.0, "tail": "cdf"}),
    ]


def observed(p):
    from scipy.stats import pearson3
    return float(getattr(pearson3, p["tail"])(p["x"], p["skew"]))


def expected(p):
    # Pearson type III with zero mean, unit variance and skew g is a shifted gamma variable:
    # X = (G - a) * g / 2 with G ~ Gamma(a) and a = 4 / g**2. For integer a the gamma
    # distribution function is a finite Poisson sum, so no numerical library is needed.
    x, g = p["x"], p["skew"]
    if g == 0:
        cdf = 0.5 * (1 + math.erf(x / math.sqrt(2)))
    else:
        a = int(round(4 / g ** 2))
        t = a + 2 * x / g                    # value of G that corresponds to x
        upper = math.exp(-t) * sum(t ** k / math.factorial(k) for k in range(a)) if t > 0 else 1.0
        cdf = 1 - upper if g > 0 else upper  # a negative skew mirrors the distribution
    return cdf if p["tail"] == "cdf" else 1 - cdf
