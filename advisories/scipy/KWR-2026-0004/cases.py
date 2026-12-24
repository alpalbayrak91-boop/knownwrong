"""scipy.stats.truncnorm.stats, var, std, and moment return wrong values for array shape parameters."""
import math


def cases():
    return [
        ("stats v, wide array a, b (silent)", True,
         {"fn": "stats", "a": [-3.0, -2.0], "b": [3.0, 2.0], "moments": "v"}),
        ("stats mv, wide array a, b (silent)", True,
         {"fn": "stats", "a": [-3.5, -2.5, -2.0], "b": [3.5, 2.5, 2.0], "moments": "mv"}),
        ("var, wide array a, b (silent)", True,
         {"fn": "var", "a": [-4.0, -2.0], "b": [4.0, 2.0]}),
        ("std, wide array a, b (silent)", True,
         {"fn": "std", "a": [-3.0, -2.0], "b": [3.0, 2.0]}),
        ("moment(2), wide array a, b (silent)", True,
         {"fn": "moment", "n": 2, "a": [-3.0, -2.0], "b": [3.0, 2.0]}),
        ("stats v, scalar a, b", False,
         {"fn": "stats", "a": 0.0, "b": 1.0, "moments": "v"}),
        ("stats v, length-1 array a, b", False,
         {"fn": "stats", "a": [-2.0], "b": [2.0], "moments": "v"}),
        ("stats m, wide array a, b", False,
         {"fn": "stats", "a": [-3.0, -2.0], "b": [3.0, 2.0], "moments": "m"}),
        ("var, scalar a, b", False,
         {"fn": "var", "a": -2.0, "b": 2.0}),
    ]


def _tolist(x):
    if isinstance(x, tuple):
        return [_tolist(v) for v in x]
    return x.tolist() if hasattr(x, "tolist") else float(x)


def observed(p):
    from scipy.stats import truncnorm

    fn = p.get("fn", "stats")
    loc = p.get("loc", 0.0)
    scale = p.get("scale", 1.0)
    if fn == "var":
        res = truncnorm.var(p["a"], p["b"], loc=loc, scale=scale)
    elif fn == "std":
        res = truncnorm.std(p["a"], p["b"], loc=loc, scale=scale)
    elif fn == "moment":
        res = truncnorm.moment(p["n"], p["a"], p["b"], loc=loc, scale=scale)
    else:
        res = truncnorm.stats(p["a"], p["b"], loc=loc, scale=scale, moments=p["moments"])
    return _tolist(res)


def expected(p):
    def phi(x):
        return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    def Phi(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    loc = p.get("loc", 0.0)
    scale = p.get("scale", 1.0)

    def one(a, b):
        z = Phi(b) - Phi(a)
        mean_std = (phi(a) - phi(b)) / z
        var_std = 1.0 + (a * phi(a) - b * phi(b)) / z - mean_std * mean_std
        mean = loc + scale * mean_std
        var = (scale ** 2) * var_std
        return mean, var

    fn = p.get("fn", "stats")
    a, b = p["a"], p["b"]
    if isinstance(a, (list, tuple)):
        pairs = [one(ai, bi) for ai, bi in zip(a, b)]
        means = [pair[0] for pair in pairs]
        variances = [pair[1] for pair in pairs]
        if fn == "var":
            return variances
        if fn == "std":
            return [math.sqrt(v) for v in variances]
        if fn == "moment":
            return [v + m * m for m, v in pairs]
        if p["moments"] == "m":
            return means
        if p["moments"] == "v":
            return variances
        return [means, variances]

    mean, var = one(a, b)
    if fn == "var":
        return var
    if fn == "std":
        return math.sqrt(var)
    if fn == "moment":
        return var + mean * mean
    if p["moments"] == "m":
        return mean
    if p["moments"] == "v":
        return var
    return [mean, var]
