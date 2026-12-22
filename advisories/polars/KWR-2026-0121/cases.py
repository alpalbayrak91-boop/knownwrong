"""Weighted rolling_mean misaligns weights in leading partial windows."""


def cases():
    return [
        ("window 2, min_samples 1", True,
         {"values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 2,
          "weights": [1.0, 2.0], "min_samples": 1}),
        ("window 3, min_samples 1", True,
         {"values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 1}),
        ("window 3, min_samples 2", True,
         {"values": [2.0, 4.0, 6.0, 8.0, 10.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 2}),
        ("same weights, but min_samples equals window 2", False,
         {"values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 2,
          "weights": [1.0, 2.0], "min_samples": 2}),
        ("same weights, but min_samples equals window 3", False,
         {"values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": [1.0, 2.0, 3.0], "min_samples": 3}),
        ("partial windows, but no weights supplied", False,
         {"values": [1.0, 2.0, 3.0, 4.0, 5.0], "window_size": 3,
          "weights": None, "min_samples": 1}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"a": p["values"]})
    out = df.select(
        pl.col("a").rolling_mean(
            window_size=p["window_size"],
            weights=p["weights"],
            min_samples=p["min_samples"],
        )
    )
    return [None if v is None else float(v) for v in out["a"].to_list()]


def expected(p):
    # The documented weighted aggregation is "their sum divided by the sum of
    # the weights". A trailing window includes the current row, so the last
    # weight belongs to that row. For a leading partial window, use the same
    # number of rightmost weights as values and renormalize by their sum.
    values = p["values"]
    weights = p["weights"]
    w = p["window_size"]
    if weights is None:
        weights = [1.0] * w

    out = []
    for i in range(len(values)):
        start = max(0, i - w + 1)
        window = values[start:i + 1]
        if len(window) < p["min_samples"]:
            out.append(None)
            continue
        used_weights = weights[w - len(window):]
        numerator = sum(v * weight for v, weight in zip(window, used_weights))
        out.append(numerator / sum(used_weights))
    return out
