"""polars dt.cast_time_zone applies the target UTC offset twice for UTC-aware input."""
from datetime import datetime, timedelta, timezone


def cases():
    return [
        ("UTC to US/Central, winter", True,
         {"ts": "2022-01-01T00:00:00", "dst": "US/Central"}),
        ("UTC to Asia/Tokyo", True,
         {"ts": "2022-03-15T06:30:00", "dst": "Asia/Tokyo"}),
        ("UTC to Asia/Kolkata, half-hour offset", True,
         {"ts": "2022-07-01T12:00:00", "dst": "Asia/Kolkata"}),
        ("UTC to UTC has zero offset", False,
         {"ts": "2022-01-01T00:00:00", "dst": "UTC"}),
        ("UTC to Africa/Abidjan has zero offset", False,
         {"ts": "2022-03-15T06:30:00", "dst": "Africa/Abidjan"}),
        ("UTC to Atlantic/Reykjavik has zero offset", False,
         {"ts": "2022-07-01T12:00:00", "dst": "Atlantic/Reykjavik"}),
    ]


def observed(p):
    import polars as pl

    stamp = datetime.fromisoformat(p["ts"]).replace(tzinfo=timezone.utc)
    frame = pl.from_dict({"datetime": [stamp]})
    expr = pl.col("datetime")
    convert = getattr(expr.dt, "cast_time_zone", None)
    if convert is None:
        # The same public operation was later renamed convert_time_zone.
        convert = expr.dt.convert_time_zone
    result = frame.select(convert(p["dst"]))
    # Compare wall-clock fields separately from the timezone metadata.
    return result["datetime"][0].replace(tzinfo=None).isoformat()


def expected(p):
    # Documented rule: "This does not change the underlying data, only the time
    # zone tag." Thus the UTC instant stays fixed and local wall time is UTC
    # plus the target offset. These are IANA offset facts at the selected
    # instants: US/Central is on CST in January; Tokyo and Kolkata use their
    # fixed modern offsets; the three near-miss zones have zero offset then.
    offset_minutes = {
        "US/Central": -6 * 60,
        "Asia/Tokyo": 9 * 60,
        "Asia/Kolkata": 5 * 60 + 30,
        "UTC": 0,
        "Africa/Abidjan": 0,
        "Atlantic/Reykjavik": 0,
    }
    utc = datetime.fromisoformat(p["ts"]).replace(tzinfo=timezone.utc)
    target = timezone(timedelta(minutes=offset_minutes[p["dst"]]))
    return utc.astimezone(target).replace(tzinfo=None).isoformat()
