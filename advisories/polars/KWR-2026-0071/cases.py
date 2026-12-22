"""Centered weighted rolling_mean misaligns weights when n_rows < window_size."""


def cases():
    return [
        ("2 rows, window 3, symmetric weights", True,
         {"values": [1, 2], "window": 3,
          "weights": [0.25, 0.5, 0.25], "min_samples": 2}),
        ("3 rows, window 5, symmetric weights", True,
         {"values": [1, 2, 3], "window": 5,
          "weights": [0.1, 0.2, 0.4, 0.2, 0.1], "min_samples": 2}),
        ("2 rows, window 4, asymmetric weights", True,
         {"values": [10, 20], "window": 4,
          "weights": [0.1, 0.2, 0.3, 0.4], "min_samples": 2}),
        # With min_samples=window_size, partial edge windows are null. These
        # near misses therefore exercise only complete windows, which work
        # correctly on both releases.
        ("3 rows, window 3, complete windows only", False,
         {"values": [1, 2, 3], "window": 3,
          "weights": [0.25, 0.5, 0.25], "min_samples": 3}),
        ("4 rows, window 3, complete windows only", False,
         {"values": [1, 2, 3, 4], "window": 3,
          "weights": [0.25, 0.5, 0.25], "min_samples": 3}),
        ("5 rows, window 3, complete windows only", False,
         {"values": [1, 2, 3, 4, 5], "window": 3,
          "weights": [0.25, 0.5, 0.25], "min_samples": 3}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"a": p["values"]}).with_columns(
        pl.col("a").rolling_mean(
            window_size=p["window"],
            weights=p["weights"],
            min_samples=p["min_samples"],
            center=True,
        ).alias("m")
    )
    return [None if v is None else float(v) for v in df["m"].to_list()]


def expected(p):
    # The expected rule is that available positions retain their corresponding
    # weights: the result is sum(weight * value) / sum(available weights).
    # center=True places w//2 window positions to the left of the current row.
    # Fewer than min_samples available values produces null (None).
    vals = p["values"]
    w = p["window"]
    weights = p["weights"]
    n = len(vals)
    left = w // 2
    out = []
    for i in range(n):
        num = 0.0
        den = 0.0
        count = 0
        for j in range(w):
            idx = i + j - left
            if 0 <= idx < n:
                num += weights[j] * vals[idx]
                den += weights[j]
                count += 1
        out.append(None if count < p["min_samples"] else num / den)
    return out
