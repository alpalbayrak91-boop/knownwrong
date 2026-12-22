"""scipy.stats.truncnorm.stats returns wrong variances for array shape parameters."""
import math


def cases():
    return [
        ("array a, b, variance", True,
         {"a": [0.0, 1.0, 2.0], "b": [1.0, 2.0, 3.0], "moments": "v"}),
        ("array a, b, mean and variance", True,
         {"a": [0.0, 1.0], "b": [1.0, 2.0], "moments": "mv"}),
        ("array a, b, negative lower bound", True,
         {"a": [-1.0, 0.5], "b": [0.0, 1.5], "moments": "v"}),
        ("scalar a, b, variance", False,
         {"a": 0.0, "b": 1.0, "moments": "v"}),
        ("scalar a, b, mean and variance", False,
         {"a": 1.0, "b": 2.0, "moments": "mv"}),
        ("array a, b, mean only", False,
         {"a": [0.0, 1.0, 2.0], "b": [1.0, 2.0, 3.0], "moments": "m"}),
    ]


def observed(p):
    from scipy.stats import truncnorm
    res = truncnorm.stats(p["a"], p["b"], moments=p["moments"])
    vector = isinstance(p["a"], (list, tuple))

    if p["moments"] == "mv":
        mean, var = res
        if vector:
            return [[float(x) for x in mean], [float(x) for x in var]]
        return [float(mean), float(var)]
    if vector:
        return [float(x) for x in res]
    return float(res)


def expected(p):
    # A standard normal variable truncated to [a, b] has
    #   mean = (phi(a) - phi(b)) / (Phi(b) - Phi(a))
    #   var  = 1 + (a*phi(a) - b*phi(b)) / (Phi(b) - Phi(a)) - mean**2,
    # where phi is the standard normal density and Phi its CDF.
    def phi(x):
        return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    def Phi(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def one(a, b):
        z = Phi(b) - Phi(a)
        mean = (phi(a) - phi(b)) / z
        var = 1.0 + (a * phi(a) - b * phi(b)) / z - mean * mean
        return mean, var

    a, b = p["a"], p["b"]
    if isinstance(a, (list, tuple)):
        pairs = [one(ai, bi) for ai, bi in zip(a, b)]
        means = [pair[0] for pair in pairs]
        variances = [pair[1] for pair in pairs]
    else:
        means, variances = one(a, b)

    if p["moments"] == "m":
        return means
    if p["moments"] == "v":
        return variances
    return [means, variances]
