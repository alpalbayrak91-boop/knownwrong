"""Weighted rolling aggregations misalign weights in leading partial windows."""

import math


def cases():
    return [
        ("mean, window 2, min_samples 1", True,
         {"fn": "rolling_mean", "values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 2,
          "weights": [1.0, 2.0], "min_samples": 1, "dtype": "Float64"}),
        ("mean, window 3, min_samples 2", True,
         {"fn": "rolling_mean", "values": [2, 4, 6, 8, 10], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 2, "dtype": "Int64"}),
        ("sum, window 3, min_samples 1", True,
         {"fn": "rolling_sum", "values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 1, "dtype": "Float32"}),
        ("var, window 3, min_samples 2", True,
         {"fn": "rolling_var", "values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 2, "dtype": "Float64"}),
        ("std, window 3, min_samples 2", True,
         {"fn": "rolling_std", "values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 2, "dtype": "Float64"}),
        ("min, window 3, min_samples 1", True,
         {"fn": "rolling_min", "values": [3.0, 1.0, 2.0, 4.0, 5.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 1, "dtype": "Float64"}),
        ("max, window 3, min_samples 2", True,
         {"fn": "rolling_max", "values": [3.0, 1.0, 2.0, 4.0, 5.0], "window_size": 3,
          "weights": [3.0, 2.0, 1.0], "min_samples": 2, "dtype": "Float64"}),
        ("mean, min_samples equals window 2", False,
         {"fn": "rolling_mean", "values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 2,
          "weights": [1.0, 2.0], "min_samples": 2, "dtype": "Float64"}),
        ("sum, min_samples equals window 3", False,
         {"fn": "rolling_sum", "values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 3, "dtype": "Float64"}),
        ("mean, partial windows, no weights supplied", False,
         {"fn": "rolling_mean", "values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": None, "min_samples": 1, "dtype": "Float64"}),
    ]


def observed(p):
    import polars as pl
    dtype = getattr(pl, p.get("dtype", "Float64"))
    s = pl.Series("a", p["values"], dtype=dtype)
    fn = getattr(pl.col("a"), p.get("fn", "rolling_mean"))
    out = pl.DataFrame({"a": s}).select(
        fn(
            window_size=p["window_size"],
            weights=p["weights"],
            min_samples=p["min_samples"],
        )
    )
    return [None if v is None else float(v) for v in out["a"].to_list()]


def expected(p):
    values = p["values"]
    w = p["window_size"]
    weights = p["weights"] if p["weights"] is not None else [1.0] * w
    fn = p.get("fn", "rolling_mean")

    out = []
    for i in range(len(values)):
        start = max(0, i - w + 1)
        window = [float(v) for v in values[start:i + 1]]
        if len(window) < p["min_samples"]:
            out.append(None)
            continue
        used_weights = [float(wt) for wt in weights[w - len(window):]]
        if fn == "rolling_mean":
            out.append(sum(v * wt for v, wt in zip(window, used_weights)) / sum(used_weights))
        elif fn == "rolling_sum":
            out.append(sum(v * wt for v, wt in zip(window, used_weights)))
        elif fn in ("rolling_var", "rolling_std"):
            if p["weights"] is None:
                if len(window) < 2:
                    out.append(None)
                    continue
                mean = sum(window) / len(window)
                var = max(0.0, sum((v - mean) ** 2 for v in window) / (len(window) - 1))
                out.append(var if fn == "rolling_var" else math.sqrt(var))
            else:
                wtot = sum(used_weights)
                mean = sum(v * wt for v, wt in zip(window, used_weights)) / wtot
                var = max(0.0, sum(v * v * wt for v, wt in zip(window, used_weights)) / wtot - mean * mean)
                out.append(var if fn == "rolling_var" else math.sqrt(var))
        elif fn == "rolling_min":
            out.append(min(v * wt for v, wt in zip(window, used_weights)))
        elif fn == "rolling_max":
            out.append(max(v * wt for v, wt in zip(window, used_weights)))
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
