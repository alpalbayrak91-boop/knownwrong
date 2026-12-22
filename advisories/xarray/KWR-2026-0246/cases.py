"""xarray DataArray.mean() overflows on datetime64 arrays with sufficiently long spans."""
import datetime


def cases():
    return [
        ("ns, 1678 to 2260", True,
         {"dates": ["1678-01-01", "2260-01-01"], "unit": "ns"}),
        ("ns, 1700 to 2200", True,
         {"dates": ["1700-01-01", "2200-01-01"], "unit": "ns"}),
        ("ns, 1680 to 2200", True,
         {"dates": ["1680-01-01", "2200-01-01"], "unit": "ns"}),
        ("ns, 1900 to 2100 (span fits in int64)", False,
         {"dates": ["1900-01-01", "2100-01-01"], "unit": "ns"}),
        ("ns, 1900 to 2000 (shorter span)", False,
         {"dates": ["1900-01-01", "2000-01-01"], "unit": "ns"}),
        ("us, same long calendar span but coarser unit", False,
         {"dates": ["1678-01-01", "2260-01-01"], "unit": "us"}),
    ]


def observed(p):
    import numpy as np
    import xarray as xr

    array = np.array(p["dates"], dtype="datetime64[%s]" % p["unit"])
    times = xr.DataArray(array, dims=["time"])
    return str(times.mean().values)


def expected(p):
    # A datetime64 is an integer number of ticks since 1970-01-01, and the
    # arithmetic mean of two timestamps is the midpoint of those tick counts.
    # Python integers avoid the int64 overflow. Every input is at midnight and
    # the number of ticks per day is even, so each two-value midpoint is exact.
    ticks_per_second = {"ns": 10 ** 9, "us": 10 ** 6}[p["unit"]]
    ticks_per_day = 86400 * ticks_per_second
    epoch = datetime.date(1970, 1, 1).toordinal()

    ticks = []
    for text in p["dates"]:
        year, month, day = (int(part) for part in text.split("-"))
        days = datetime.date(year, month, day).toordinal() - epoch
        ticks.append(days * ticks_per_day)

    mean_ticks = sum(ticks) // len(ticks)
    days, remainder = divmod(mean_ticks, ticks_per_day)
    date = datetime.date.fromordinal(epoch + days)
    seconds, fraction = divmod(remainder, ticks_per_second)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)

    base = "%04d-%02d-%02dT%02d:%02d:%02d" % (
        date.year, date.month, date.day, hours, minutes, seconds
    )
    if p["unit"] == "ns":
        return base + ".%09d" % fraction
    return base + ".%06d" % fraction
