"""polars rolling_quantile(interpolation='nearest') can select the wrong order statistic."""


def cases():
    return [
        (
            "n=10, q=0.9: nearest index 8, affected index 9",
            True,
            {"values": list(range(10)), "q": 0.9, "window": 10, "interpolation": "nearest"},
        ),
        (
            "n=5, q=0.6: nearest index 2, affected index 3",
            True,
            {"values": [50, 10, 40, 20, 30], "q": 0.6, "window": 5, "interpolation": "nearest"},
        ),
        (
            "n=7, q=0.9: nearest index 5, affected index 6",
            True,
            {"values": [7, 1, 6, 2, 5, 3, 4], "q": 0.9, "window": 7, "interpolation": "nearest"},
        ),
        (
            "n=7, q=0.2: both index calculations give 1",
            False,
            {"values": [7, 1, 6, 2, 5, 3, 4], "q": 0.2, "window": 7, "interpolation": "nearest"},
        ),
        (
            "position 1.75 genuinely rounds up",
            False,
            {"values": [3, 1, 4, 1, 5, 9, 2, 6], "q": 0.25, "window": 8, "interpolation": "nearest"},
        ),
        (
            "integer position 3 needs no rounding",
            False,
            {"values": [50, 10, 40, 20, 30], "q": 0.75, "window": 5, "interpolation": "nearest"},
        ),
        (
            "same quantile and window with linear interpolation",
            False,
            {"values": list(range(10)), "q": 0.9, "window": 10, "interpolation": "linear"},
        ),
    ]


def observed(p):
    import polars as pl

    s = pl.Series(p["values"], dtype=pl.Float64)
    out = s.rolling_quantile(
        p["q"], window_size=p["window"], interpolation=p["interpolation"]
    )
    return float(out[-1])


def expected(p):
    # The pandas/numpy rule requested in the issue defines "nearest" as
    # "i or j, whichever is nearest", where i and j bracket the virtual
    # sorted position q * (n - 1). Thus round that position; linear
    # interpolation instead blends the two bracketing values. No nearest
    # case here is an exact half-way tie.
    window = sorted(p["values"][-p["window"]:])
    pos = p["q"] * (p["window"] - 1)

    if p["interpolation"] == "nearest":
        return float(window[int(pos + 0.5)])

    lower = int(pos)
    fraction = pos - lower
    if fraction == 0:
        return float(window[lower])
    return float(window[lower] + fraction * (window[lower + 1] - window[lower]))
