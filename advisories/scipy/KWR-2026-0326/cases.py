"""truncnorm.var, std, stats and moment collapse several truncation intervals into one repeated, wrong value.

When a and b hold several values, affected releases pool the terms of all intervals into one sum and return the same
number for every interval. The mean is computed per interval and is right. The reference below uses the closed form of
the truncated normal moments: with phi the standard normal density and Z = Phi(b) - Phi(a),
E[X^n] = (n - 1) E[X^(n-2)] + (a^(n-1) phi(a) - b^(n-1) phi(b)) / Z, and Y = loc + scale * X.
"""
import math


def cases():
    return [
        ("variance for two different intervals", True,
         {"func": "var", "a": [-1.0, -1.0], "b": [2.0, 1.0], "loc": 0.0, "scale": 1.0}),
        ("variance for another pair of intervals", True,
         {"func": "var", "a": [-2.0, 0.0], "b": [1.0, 2.0], "loc": 0.0, "scale": 1.0}),
        ("variance for two wide intervals", True,
         {"func": "var", "a": [-3.0, -2.0], "b": [3.0, 2.0], "loc": 0.0, "scale": 1.0}),
        ("standard deviation for three intervals", True,
         {"func": "std", "a": [-3.0, -4.0, -5.0], "b": [3.0, 5.0, 4.0], "loc": 1.0, "scale": 2.0}),
        ("skewness and kurtosis for two wide intervals", True,
         {"func": "stats", "moments": "sk", "a": [-3.0, -4.0], "b": [4.0, 3.0], "loc": 0.0, "scale": 1.0}),
        ("entirely scalar arguments", False, {"func": "var", "a": -1.0, "b": 1.0, "loc": 0.0, "scale": 1.0}),
        ("one-element array bounds", False, {"func": "var", "a": [-1.0], "b": [2.0], "loc": 0.0, "scale": 1.0}),
        ("one-element array bounds with non-unit scalar scale", False,
         {"func": "var", "a": [-1.0], "b": [2.0], "loc": 0.0, "scale": 2.0}),
        ("mean of two intervals", False,
         {"func": "mean", "a": [-1.0, -1.0], "b": [2.0, 1.0], "loc": 0.0, "scale": 1.0}),
    ]


def _phi(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _raw(a, b, n):
    """E[X^k] for k = 0..n of a standard normal truncated to [a, b]."""
    z = _Phi(b) - _Phi(a)
    m = [1.0, (_phi(a) - _phi(b)) / z]
    for k in range(2, n + 1):
        m.append((k - 1) * m[k - 2] + (a ** (k - 1) * _phi(a) - b ** (k - 1) * _phi(b)) / z)
    return m


def _one(func, a, b, loc, scale, p):
    m = _raw(a, b, 4)
    var = m[2] - m[1] ** 2
    if func == "mean":
        return loc + scale * m[1]
    if func == "var":
        return scale ** 2 * var
    if func == "std":
        return scale * math.sqrt(var)
    if func == "moment":
        # E[(loc + scale X)^n]
        return sum(math.comb(p["n"], k) * loc ** (p["n"] - k) * scale ** k * m[k] for k in range(p["n"] + 1))
    central3 = m[3] - 3 * m[1] * m[2] + 2 * m[1] ** 3
    central4 = m[4] - 4 * m[1] * m[3] + 6 * m[1] ** 2 * m[2] - 3 * m[1] ** 4
    values = {"m": loc + scale * m[1], "v": scale ** 2 * var, "s": central3 / var ** 1.5, "k": central4 / var ** 2 - 3}
    return [values[c] for c in p["moments"]]


def _at(x, i):
    return x[i] if isinstance(x, list) else x


def _size(p):
    return max(len(p[k]) for k in ("a", "b", "loc", "scale") if isinstance(p[k], list)) if any(
        isinstance(p[k], list) for k in ("a", "b", "loc", "scale")) else None


def expected(p):
    size = _size(p)
    count = size or 1
    out = [_one(p["func"], _at(p["a"], i), _at(p["b"], i), _at(p["loc"], i), _at(p["scale"], i), p) for i in range(count)]
    if p["func"] == "stats":
        # one list per requested moment, each holding one value per interval
        out = [[row[j] for row in out] for j in range(len(p["moments"]))]
        return out if size else [r[0] for r in out]
    return out if size else out[0]


def observed(p):
    import numpy as np
    from scipy.stats import truncnorm

    def build(x):
        kind = p.get("container", "list")
        if not isinstance(x, list):
            return x
        return tuple(x) if kind == "tuple" else (np.array(x) if kind == "ndarray" else list(x))

    a, b, loc, scale = (build(p[k]) for k in ("a", "b", "loc", "scale"))
    f = truncnorm
    if p["func"] == "stats":
        r = f.stats(a, b, loc=loc, scale=scale, moments=p["moments"])
        r = [r] if len(p["moments"]) == 1 else list(r)
        return [np.asarray(v).tolist() for v in r]
    if p["func"] == "moment":
        return np.asarray(f.moment(p["n"], a, b, loc=loc, scale=scale)).tolist()
    return np.asarray(getattr(f, p["func"])(a, b, loc=loc, scale=scale)).tolist()
