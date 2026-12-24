"""Executable condition and workaround for KWR-2026-0029."""
import datetime


def sample(rng):
    calendar = rng.choice([
        "DatetimeNoLeap",
        "Datetime360Day",
        "DatetimeAllLeap",
        "DatetimeProlepticGregorian",
    ])
    year = rng.randint(100, 2000)
    n = rng.choice([2, 3, 4, 5, 6])
    regime = rng.choice(["below", "above", "near", "skewed_below", "skewed_above"])

    if regime == "below":
        day_offsets = [0] + [rng.randint(1000, 100000) for _ in range(n - 1)]
    elif regime == "above":
        day_offsets = [0] + [rng.randint(120000, 300000) for _ in range(n - 1)]
    elif regime == "near":
        if n == 2:
            day_offsets = [0, rng.randint(213490, 213520)]
        else:
            day_offsets = [0] + [rng.randint(100000, 140000) for _ in range(n - 1)]
    elif regime == "skewed_below":
        if n == 2:
            day_offsets = [0, rng.randint(150000, 213000)]
        else:
            day_offsets = [0] * (n - 1) + [rng.randint(215000, min(300000, 105000 * n))]
    else:
        if n == 2:
            day_offsets = [0, rng.randint(214000, 260000)]
        else:
            day_offsets = [0] + [rng.randint(165000, 205000) for _ in range(n - 1)]

    rng.shuffle(day_offsets)
    return {
        "calendar": calendar,
        "year": year,
        "day_offsets": day_offsets,
    }


def applies(p):
    offsets = p["day_offsets"]
    min_d = min(offsets)
    n = len(offsets)
    # Overflow occurs when mean(x - min(x)) in nanoseconds exceeds int64 max.
    return sum(d - min_d for d in offsets) * 86400 * (10 ** 9) > ((1 << 63) - 1) * n


def workaround(p):
    import cftime
    import xarray as xr

    cls = getattr(cftime, p["calendar"])
    base = cls(p["year"], 1, 1)
    dates = [base + datetime.timedelta(days=d) for d in p["day_offsets"]]
    da = xr.DataArray(dates, dims=["t"])
    start = da.min().values.item()
    secs = [(val - start).total_seconds() for val in da.values]
    mean_sec = sum(secs) / len(secs)
    return str(start + datetime.timedelta(seconds=mean_sec))
