"""Centered weighted rolling aggregations misalign weights in partial edge windows for any n_rows."""

import math


def cases():
    return [
        ("mean, 2 rows, window 3, symmetric weights", True,
         {"fn": "rolling_mean", "values": [1, 2], "window": 3,
          "weights": [0.25, 0.5, 0.25], "min_samples": 2, "dtype": "Int64"}),
        ("mean, 4 rows, window 3, asymmetric weights (n > w)", True,
         {"fn": "rolling_mean", "values": [1, 2, 3, 4], "window": 3,
          "weights": [0.1, 0.2, 0.7], "min_samples": 2, "dtype": "Float64"}),
        ("sum, 1 row, window 6, asymmetric weights", True,
         {"fn": "rolling_sum", "values": [1], "window": 6,
          "weights": [1, 10, 100, 1000, 10000, 100000], "min_samples": 0, "dtype": "Int64"}),
        ("var, 3 rows, window 3, asymmetric weights", True,
         {"fn": "rolling_var", "values": [1.0, 2.0, 3.0], "window": 3,
          "weights": [0.1, 0.2, 0.7], "min_samples": 2, "dtype": "Float64"}),
        ("std, 3 rows, window 3, asymmetric weights", True,
         {"fn": "rolling_std", "values": [1.0, 2.0, 3.0], "window": 3,
          "weights": [0.1, 0.2, 0.7], "min_samples": 2, "dtype": "Float32"}),
        ("min, 2 rows, window 3, asymmetric weights", True,
         {"fn": "rolling_min", "values": [1, 2], "window": 3,
          "weights": [1.0, 2.0, 10.0], "min_samples": 2, "dtype": "Float64"}),
        ("max, 3 rows, window 5, asymmetric weights", True,
         {"fn": "rolling_max", "values": [1, 2, 3], "window": 5,
          "weights": [1.0, 2.0, 3.0, 4.0, 5.0], "min_samples": 2, "dtype": "Float64"}),
        ("mean, 3 rows, window 3, complete windows only", False,
         {"fn": "rolling_mean", "values": [1, 2, 3], "window": 3,
          "weights": [0.25, 0.5, 0.25], "min_samples": 3, "dtype": "Int64"}),
        ("sum, 4 rows, window 3, complete windows only", False,
         {"fn": "rolling_sum", "values": [1, 2, 3, 4], "window": 3,
          "weights": [0.1, 0.2, 0.7], "min_samples": 3, "dtype": "Float64"}),
        ("mean, 2 rows, window 3, weights=None", False,
         {"fn": "rolling_mean", "values": [1, 2], "window": 3,
          "weights": None, "min_samples": 2, "dtype": "Float64"}),
    ]


def observed(p):
    import polars as pl
    dtype = getattr(pl, p.get("dtype", "Float64"))
    s = pl.Series("a", p["values"], dtype=dtype)
    fn = getattr(pl.col("a"), p.get("fn", "rolling_mean"))
    df = pl.DataFrame({"a": s}).with_columns(
        fn(
            window_size=p["window"],
            weights=p["weights"],
            min_samples=p["min_samples"],
            center=True,
        ).alias("m")
    )
    return [None if v is None else float(v) for v in df["m"].to_list()]


def expected(p):
    vals = p["values"]
    w = p["window"]
    weights = p["weights"] if p["weights"] is not None else [1.0] * w
    fn = p.get("fn", "rolling_mean")
    n = len(vals)
    left = w // 2
    out = []
    for i in range(n):
        pairs = []
        for j in range(w):
            idx = i + j - left
            if 0 <= idx < n:
                pairs.append((float(weights[j]), float(vals[idx])))
        if len(pairs) < p["min_samples"]:
            out.append(None)
            continue
        if fn == "rolling_mean":
            wtot = sum(wt for wt, _ in pairs)
            out.append(sum(wt * v for wt, v in pairs) / wtot)
        elif fn == "rolling_sum":
            out.append(sum(wt * v for wt, v in pairs))
        elif fn in ("rolling_var", "rolling_std"):
            if p["weights"] is None:
                if len(pairs) < 2:
                    out.append(None)
                    continue
                vals_only = [v for _, v in pairs]
                mean = sum(vals_only) / len(vals_only)
                var = max(0.0, sum((v - mean) ** 2 for v in vals_only) / (len(vals_only) - 1))
                out.append(var if fn == "rolling_var" else math.sqrt(var))
            else:
                wtot = sum(wt for wt, _ in pairs)
                mean = sum(wt * v for wt, v in pairs) / wtot
                var = sum(wt * v * v for wt, v in pairs) / wtot - mean * mean
                var = max(0.0, var)
                out.append(var if fn == "rolling_var" else math.sqrt(var))
        elif fn == "rolling_min":
            out.append(min(wt * v for wt, v in pairs))
        elif fn == "rolling_max":
            out.append(max(wt * v for wt, v in pairs))
    return out


def same(a, b):
    # Float32 intermediate rounding in Polars requires a 1e-4 relative/absolute tolerance.
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
        elif not math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-4):
            return False
    return True
