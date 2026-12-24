"""Narrow integer subtraction, abs, or squaring wraps in statsmodels eval_measures."""

import math
import statistics


def cases():
    return [
        ("mse int16, squared differences overflow", True,
         {"fn": "mse", "dtype": "int16",
          "a": [1000, 2000, 3000], "b": [1000, 1000, 1000]}),
        ("rmse int16, squared differences overflow", True,
         {"fn": "rmse", "dtype": "int16",
          "a": [1000, 2000, 3000], "b": [1000, 1000, 1000]}),
        ("bias uint8, a negative difference wraps", True,
         {"fn": "bias", "dtype": "uint8",
          "a": [1, 2, 3], "b": [3, 2, 1]}),
        ("meanabs uint8, a negative difference wraps", True,
         {"fn": "meanabs", "dtype": "uint8",
          "a": [1, 2, 3], "b": [3, 2, 1]}),
        ("maxabs uint8, a negative difference wraps", True,
         {"fn": "maxabs", "dtype": "uint8",
          "a": [1, 2, 3], "b": [3, 2, 1]}),
        ("medianbias uint8, negative differences wrap", True,
         {"fn": "medianbias", "dtype": "uint8",
          "a": [1, 2, 3, 4], "b": [3, 2, 1, 2]}),
        ("medianabs uint8, majority negative differences wrap", True,
         {"fn": "medianabs", "dtype": "uint8",
          "a": [1, 1, 2, 3], "b": [3, 4, 5, 1]}),
        ("vare uint8, a negative difference wraps", True,
         {"fn": "vare", "dtype": "uint8",
          "a": [1, 2, 3, 4], "b": [3, 2, 1, 2]}),
        ("stde uint8, a negative difference wraps", True,
         {"fn": "stde", "dtype": "uint8",
          "a": [1, 2, 3, 4], "b": [3, 2, 1, 2]}),
        ("iqr uint8, a negative difference wraps", True,
         {"fn": "iqr", "dtype": "uint8",
          "a": [1, 2, 3, 4], "b": [3, 2, 1, 2]}),
        ("maxabs int8, abs(-128) wraps", True,
         {"fn": "maxabs", "dtype": "int8",
          "a": [-128, 1, 2, 3], "b": [0, 1, 2, 3]}),
        # Near misses: every intermediate operation fits its dtype.
        ("mse int16, squared differences fit", False,
         {"fn": "mse", "dtype": "int16",
          "a": [10, 20, 30], "b": [10, 10, 10]}),
        ("mse uint8, negative diff whose square fits", False,
         {"fn": "mse", "dtype": "uint8",
          "a": [1, 2, 3, 4], "b": [3, 2, 1, 2]}),
        ("bias uint8, differences are nonnegative", False,
         {"fn": "bias", "dtype": "uint8",
          "a": [3, 2, 3], "b": [2, 2, 2]}),
        ("meanabs uint8, differences are nonnegative", False,
         {"fn": "meanabs", "dtype": "uint8",
          "a": [3, 2, 3], "b": [2, 2, 2]}),
        ("maxabs uint8, differences are nonnegative", False,
         {"fn": "maxabs", "dtype": "uint8",
          "a": [3, 2, 3], "b": [2, 2, 2]}),
        ("vare int8, differences fit even when squares do not", False,
         {"fn": "vare", "dtype": "int8",
          "a": [20, 10, 15, 25], "b": [0, 0, 5, 5]}),
        ("bias float64, no integer wrap", False,
         {"fn": "bias", "dtype": "float64",
          "a": [1, 2, 3], "b": [3, 2, 1]}),
    ]


def observed(p):
    import numpy as np
    from statsmodels.tools import eval_measures
    a = np.array(p["a"], dtype=p["dtype"])
    b = np.array(p["b"], dtype=p.get("dtype2", p["dtype"]))
    return float(getattr(eval_measures, p["fn"])(a, b))


def expected(p):
    # Exact definitions in unbounded Python arithmetic (stdlib only).
    a = [float(x) for x in p["a"]]
    b = [float(y) for y in p["b"]]
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    fn = p["fn"]
    if fn == "mse":
        return sum(v * v for v in d) / n
    if fn == "rmse":
        return math.sqrt(sum(v * v for v in d) / n)
    if fn == "rmspe":
        pe = [(x - y) / x for x, y in zip(a, b) if x != 0.0]
        return math.sqrt((sum(v * v for v in pe) / len(pe)) * 100.0)
    if fn == "bias":
        return sum(d) / n
    if fn == "medianbias":
        return float(statistics.median(d))
    if fn == "meanabs":
        return sum(abs(v) for v in d) / n
    if fn == "medianabs":
        return float(statistics.median(abs(v) for v in d))
    if fn == "maxabs":
        return float(max(abs(v) for v in d))
    if fn == "vare":
        m = sum(d) / n
        return sum((v - m) ** 2 for v in d) / n
    if fn == "stde":
        m = sum(d) / n
        return math.sqrt(sum((v - m) ** 2 for v in d) / n)
    if fn == "iqr":
        s = sorted(d)
        i25 = round((n - 1) * 0.25)
        i75 = round((n - 1) * 0.75)
        return s[i75] - s[i25]
    raise ValueError(fn)


def same(obs, exp):
    # Small absolute tolerance so 0.0 matches ~1e-16 floating-point rounding.
    return math.isclose(obs, exp, rel_tol=1e-9, abs_tol=1e-12)
