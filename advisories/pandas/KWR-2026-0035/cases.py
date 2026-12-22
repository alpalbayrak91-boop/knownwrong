"""pandas rolling max on a non-nanosecond DatetimeIndex can ignore the window."""


def cases():
    return [
        ("max, unit s, 4D window", True, {"unit": "s", "window": "4D"}),
        ("max, unit ms, 2D window", True, {"unit": "ms", "window": "2D"}),
        ("max, unit us, 3D window", True, {"unit": "us", "window": "3D"}),
        ("max, unit ns, 4D window", False, {"unit": "ns", "window": "4D"}),
        ("max, unit ns, 2D window", False, {"unit": "ns", "window": "2D"}),
        ("max, unit s, 20D window covers everything", False, {"unit": "s", "window": "20D"}),
    ]


def expected(p):
    # The series is 0 on every day of 2023-01-01..2023-01-10 except 1 on the first day.
    # A time-based rolling window of W days at day d covers the days in (d - W, d]
    # (left-open, right-closed, as documented for time-based windows), so the max is 1
    # while the first day is still inside the window and 0 afterwards.
    days = 10
    window_days = int(p["window"].rstrip("D"))
    values = [1] + [0] * (days - 1)
    out = []
    for i in range(days):
        lo = max(0, i - window_days + 1)
        out.append(max(values[lo:i + 1]))
    return out


def observed(p):
    import pandas as pd
    dates = pd.date_range("2023-01-01", "2023-01-10")
    if p["unit"] != "ns":
        # as_unit is the public way to build a non-nanosecond index on releases
        # that predate the date_range(unit=...) keyword.
        dates = dates.as_unit(p["unit"])
    series = pd.Series(0, index=dates)
    series.iloc[0] = 1
    result = series.rolling(pd.Timedelta(p["window"])).max()
    return [int(v) for v in result.tolist()]
