"""Narrow integer subtraction or squaring wraps in statsmodels eval_measures."""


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
        # Near misses: every intermediate difference and square fits its dtype.
        ("mse int16, squared differences fit", False,
         {"fn": "mse", "dtype": "int16",
          "a": [10, 20, 30], "b": [10, 10, 10]}),
        # For unsigned inputs, nonnegative differences do not wrap.
        ("bias uint8, differences are nonnegative", False,
         {"fn": "bias", "dtype": "uint8",
          "a": [3, 2, 3], "b": [2, 2, 2]}),
        ("meanabs uint8, differences are nonnegative", False,
         {"fn": "meanabs", "dtype": "uint8",
          "a": [3, 2, 3], "b": [2, 2, 2]}),
        ("maxabs uint8, differences are nonnegative", False,
         {"fn": "maxabs", "dtype": "uint8",
          "a": [3, 2, 3], "b": [2, 2, 2]}),
    ]


def observed(p):
    import numpy as np
    from statsmodels.tools import eval_measures
    a = np.array(p["a"], dtype=p["dtype"])
    b = np.array(p["b"], dtype=p["dtype"])
    return float(getattr(eval_measures, p["fn"])(a, b))


def expected(p):
    # Documented definitions in terms of the error d = x1 - x2:
    # mse = mean(d**2), rmse = sqrt(mse), bias = mean(d),
    # meanabs = mean(abs(d)), and maxabs = max(abs(d)).
    # Python integers are unbounded, so this computation cannot wrap.
    d = [x - y for x, y in zip(p["a"], p["b"])]
    n = len(d)
    fn = p["fn"]
    if fn == "mse":
        return sum(v * v for v in d) / n
    if fn == "rmse":
        return (sum(v * v for v in d) / n) ** 0.5
    if fn == "bias":
        return sum(d) / n
    if fn == "meanabs":
        return sum(abs(v) for v in d) / n
    if fn == "maxabs":
        return float(max(abs(v) for v in d))
    raise ValueError(fn)
