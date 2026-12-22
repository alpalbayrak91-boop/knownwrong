"""polars.Series(dtype=Datetime('ms')) mis-converts pre-epoch datetimes with sub-millisecond parts."""
from datetime import datetime


def cases():
    return [
        ("pre-epoch, 1 microsecond", True, {"y": 1969, "mo": 1, "d": 1, "us": 1}),
        ("pre-epoch, 999 microseconds", True, {"y": 1969, "mo": 12, "d": 31, "us": 999}),
        ("pre-epoch, 1500 microseconds", True, {"y": 1969, "mo": 6, "d": 15, "us": 1500}),
        ("post-epoch, 1 microsecond", False, {"y": 1970, "mo": 1, "d": 1, "us": 1}),
        ("post-epoch, 999 microseconds", False, {"y": 2000, "mo": 2, "d": 29, "us": 999}),
        ("pre-epoch, exact millisecond", False, {"y": 1969, "mo": 1, "d": 1, "us": 1000}),
    ]


def observed(p):
    import polars as pl
    dt = datetime(p["y"], p["mo"], p["d"], 0, 0, 0, p["us"])
    s = pl.Series([dt], dtype=pl.Datetime("ms"))
    return int(s.dt.epoch("ms")[0])


def expected(p):
    # Casting to millisecond resolution truncates the sub-millisecond part, i.e. the
    # stored value is the number of whole milliseconds since 1970-01-01T00:00:00,
    # rounded toward the earlier instant (floor). Compute it with integer arithmetic:
    # days since epoch * 86_400_000 + whole milliseconds within the day.
    dt = datetime(p["y"], p["mo"], p["d"], 0, 0, 0, p["us"])
    epoch = datetime(1970, 1, 1)
    delta = dt - epoch                      # timedelta, exact
    total_us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    # floor division toward -infinity gives the truncated millisecond timestamp
    return total_us // 1000
