"""xarray DataArray.mean overflows nanosecond offsets on distant cftime dates."""
import datetime


def cases():
    return [
        ("noleap: 2 pts, mean offset 106752 days (just over limit)", True, {
            "calendar": "DatetimeNoLeap", "year": 1000, "day_offsets": [0, 213504],
        }),
        ("noleap: 3 skewed pts, span < 213504d but mean = 120000d", True, {
            "calendar": "DatetimeNoLeap", "year": 1000, "day_offsets": [0, 180000, 180000],
        }),
        ("360day: 2 pts, span 220000d", True, {
            "calendar": "Datetime360Day", "year": 500, "day_offsets": [0, 220000],
        }),
        ("proleptic_gregorian: 4 pts, mean = 112500d", True, {
            "calendar": "DatetimeProlepticGregorian", "year": 1000,
            "day_offsets": [0, 150000, 150000, 150000],
        }),
        ("noleap: 2 pts, mean offset 106751.5 days (just below limit)", False, {
            "calendar": "DatetimeNoLeap", "year": 1000, "day_offsets": [0, 213503],
        }),
        ("noleap: 3 skewed pts, span 250000d but mean = 83333.3d", False, {
            "calendar": "DatetimeNoLeap", "year": 1000, "day_offsets": [0, 0, 250000],
        }),
        ("all_leap: 2 pts, span 200000d", False, {
            "calendar": "DatetimeAllLeap", "year": 800, "day_offsets": [0, 200000],
        }),
        ("360day: 2 pts, span 100000d", False, {
            "calendar": "Datetime360Day", "year": 500, "day_offsets": [0, 100000],
        }),
    ]


def observed(p):
    import cftime
    import xarray as xr

    cls = getattr(cftime, p["calendar"])
    base = cls(p["year"], 1, 1)
    dates = [base + datetime.timedelta(days=d) for d in p["day_offsets"]]
    da = xr.DataArray(dates, dims=["t"])
    return str(da.mean().values.item())


def _add_fixed_year_days(year, days, month_lengths):
    year_len = sum(month_lengths)
    dy, rem = divmod(days, year_len)
    y = year + dy
    m = 1
    for ml in month_lengths:
        if rem < ml:
            break
        rem -= ml
        m += 1
    return y, m, rem + 1


def expected(p):
    offsets = p["day_offsets"]
    min_d = min(offsets)
    n = len(offsets)
    # 86400 is divisible by 2, 3, 4, 5, 6; compute exact total seconds from base.
    mean_sec = (sum(d - min_d for d in offsets) * 86400) // n
    add_days, rem_sec = divmod(mean_sec, 86400)
    total_days = min_d + add_days
    hours, rem_sec = divmod(rem_sec, 3600)
    minutes, seconds = divmod(rem_sec, 60)

    cal = p["calendar"]
    if cal == "DatetimeProlepticGregorian":
        dt = datetime.datetime(p["year"], 1, 1) + datetime.timedelta(days=total_days)
        y, m, d = dt.year, dt.month, dt.day
    elif cal == "Datetime360Day":
        y, m, d = _add_fixed_year_days(p["year"], total_days, [30] * 12)
    elif cal == "DatetimeAllLeap":
        y, m, d = _add_fixed_year_days(
            p["year"], total_days, [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        )
    else:
        y, m, d = _add_fixed_year_days(
            p["year"], total_days, [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        )
    return "%04d-%02d-%02d %02d:%02d:%02d" % (y, m, d, hours, minutes, seconds)
