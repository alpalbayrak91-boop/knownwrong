"""nbinom.logcdf uses a preceding larger quantile where vector input decreases."""
import math


def cases():
    return [
        ("issue example: drop from 5 to 0", True,
         {"x": [0, 5, 0, 5], "n": 4.8, "p": 0.45}),
        ("single drop from 5 to 0", True,
         {"x": [5, 0], "n": 4.8, "p": 0.45}),
        ("drops among positive quantiles", True,
         {"x": [5, 3, 1], "n": 4.8, "p": 0.45}),
        ("integer n is affected too", True,
         {"x": [0, 5, 0, 5], "n": 4, "p": 0.45}),
        ("sorted issue example has no drop", False,
         {"x": [0, 0, 5, 5], "n": 4.8, "p": 0.45}),
        ("sorted pair has no drop", False,
         {"x": [0, 5], "n": 4.8, "p": 0.45}),
        ("increasing positive quantiles", False,
         {"x": [1, 3, 5], "n": 4.8, "p": 0.45}),
    ]


def observed(p):
    from scipy.stats import nbinom
    values = nbinom.logcdf(p["x"], p["n"], p["p"])
    return [float(value) for value in values]


def expected(p):
    # SciPy documents "nbinom.pmf(k) = choose(k+n-1, n-1) * p**n * (1-p)**k".
    # The CDF is the sum of these masses through k=x.  Start with mass(0)=p**n
    # and use mass(k)/mass(k-1)=(n+k-1)*(1-p)/k, also valid for noninteger n.
    n, prob = p["n"], p["p"]
    result = []
    for x in p["x"]:
        mass = prob ** n
        cdf = mass
        for k in range(1, x + 1):
            mass *= (n + k - 1) * (1 - prob) / k
            cdf += mass
        result.append(math.log(cdf))
    return result
