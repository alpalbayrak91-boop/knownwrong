"""polars rolling_mean returns NaN for finite windows after a null and a NaN."""


def cases():
    return [
        ("null then nan, window 3", True,
         {"values": [None, 1.0, 3.0, float("nan"), 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
          "window": 3, "min_samples": 1}),
        ("null then nan, window 2", True,
         {"values": [None, 2.0, float("nan"), 4.0, 6.0, 8.0],
          "window": 2, "min_samples": 1}),
        ("null then nan, window 3, min_samples 2", True,
         {"values": [None, 1.0, 3.0, float("nan"), 5.0, 6.0, 7.0, 8.0, 9.0],
          "window": 3, "min_samples": 2}),
        ("no null, only nan", False,
         {"values": [1.0, 3.0, float("nan"), 5.0, 6.0, 7.0, 8.0],
          "window": 3, "min_samples": 1}),
        ("null but no nan", False,
         {"values": [None, 1.0, 3.0, 5.0, 6.0, 7.0, 8.0],
          "window": 3, "min_samples": 1}),
        ("null and nan, only one later finite-only window", False,
         {"values": [None, 2.0, float("nan"), 4.0, 6.0],
          "window": 2, "min_samples": 1}),
    ]


def observed(p):
    import polars as pl
    s = pl.Series("base", p["values"], dtype=pl.Float64)
    out = s.rolling_mean(p["window"], min_samples=p["min_samples"])
    return [None if v is None else float(v) for v in out.to_list()]


def expected(p):
    # Polars documents min_samples as "the number of values in the window that
    # should be non-null before computing a result". Nulls are skipped; NaN is
    # non-null, and an arithmetic mean involving NaN is NaN.
    vals = p["values"]
    w = p["window"]
    ms = p["min_samples"]
    out = []
    for i in range(len(vals)):
        window = vals[max(0, i - w + 1): i + 1]
        non_null = [v for v in window if v is not None]
        if len(non_null) < ms:
            out.append(None)
        elif any(v != v for v in non_null):
            out.append(float("nan"))
        else:
            out.append(sum(non_null) / len(non_null))
    return out
