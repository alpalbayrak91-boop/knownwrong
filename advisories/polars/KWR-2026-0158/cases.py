"""polars rolling_mean and rolling_sum return NaN after non-finite floats."""

import math


def cases():
    nan = float("nan")
    inf = float("inf")
    ninf = float("-inf")
    return [
        ("null then nan, mean w3 ms1", True,
         {"values": [None, 1.0, 3.0, nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
          "window": 3, "min_samples": 1, "op": "mean", "dtype": "f64"}),
        ("null then nan, sum w3 ms1", True,
         {"values": [None, 1.0, 3.0, nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
          "window": 3, "min_samples": 1, "op": "sum", "dtype": "f64"}),
        ("null then nan, f32 mean w2", True,
         {"values": [None, 2.0, nan, 4.0, 6.0, 8.0],
          "window": 2, "min_samples": 1, "op": "mean", "dtype": "f32"}),
        ("trailing null with nan, sum w2", True,
         {"values": [1.0, nan, 2.0, 3.0, 4.0, None],
          "window": 2, "min_samples": 1, "op": "sum", "dtype": "f64"}),
        ("no null with inf, sum w3", True,
         {"values": [1.0, inf, 2.0, 3.0, 4.0, 5.0],
          "window": 3, "min_samples": 1, "op": "sum", "dtype": "f64"}),
        ("no null with -inf, mean w2", True,
         {"values": [1.0, ninf, 2.0, 3.0, 4.0],
          "window": 2, "min_samples": 1, "op": "mean", "dtype": "f64"}),
        ("no null, only nan", False,
         {"values": [1.0, 3.0, nan, 5.0, 6.0, 7.0, 8.0],
          "window": 3, "min_samples": 1, "op": "mean", "dtype": "f64"}),
        ("null but no non-finite", False,
         {"values": [None, 1.0, 3.0, 5.0, 6.0, 7.0, 8.0],
          "window": 3, "min_samples": 1, "op": "mean", "dtype": "f64"}),
        ("null and nan, window 1", False,
         {"values": [None, 2.0, nan, 4.0, 6.0, 8.0],
          "window": 1, "min_samples": 1, "op": "sum", "dtype": "f64"}),
    ]


def same(a, b):
    # Float32 accumulation has ~7 decimal digits of precision vs Python float64 reference.
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
        elif math.isnan(x) or math.isnan(y):
            if not (math.isnan(x) and math.isnan(y)):
                return False
        elif math.isinf(x) or math.isinf(y):
            if x != y:
                return False
        elif not math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-5):
            return False
    return True


def observed(p):
    import polars as pl
    dtype = pl.Float32 if p.get("dtype") == "f32" else pl.Float64
    s = pl.Series("base", p["values"], dtype=dtype)
    if p.get("op", "mean") == "sum":
        out = s.rolling_sum(p["window"], min_samples=p["min_samples"])
    else:
        out = s.rolling_mean(p["window"], min_samples=p["min_samples"])
    return [None if v is None else float(v) for v in out.to_list()]


def expected(p):
    vals = p["values"]
    w = p["window"]
    ms = p["min_samples"]
    op = p.get("op", "mean")
    out = []
    for i in range(len(vals)):
        window = vals[max(0, i - w + 1): i + 1]
        non_null = [v for v in window if v is not None]
        if len(non_null) < ms:
            out.append(None)
            continue
        has_nan = any(math.isnan(v) for v in non_null)
        has_pos_inf = any(v == float("inf") for v in non_null)
        has_neg_inf = any(v == float("-inf") for v in non_null)
        if has_nan or (has_pos_inf and has_neg_inf):
            out.append(float("nan"))
        elif has_pos_inf:
            out.append(float("inf"))
        elif has_neg_inf:
            out.append(float("-inf"))
        else:
            total = sum(non_null)
            out.append(total if op == "sum" else total / len(non_null))
    return out
