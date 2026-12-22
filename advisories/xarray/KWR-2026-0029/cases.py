"""xarray DataArray.mean overflows nanosecond offsets when averaging distant cftime dates."""


def cases():
    return [
        ("586-year span, mean offset 293 years", True,
         {"year": 1000, "span": 586}),
        ("600-year span, mean offset 300 years", True,
         {"year": 400, "span": 600}),
        ("800-year span, mean offset 400 years", True,
         {"year": 1000, "span": 800}),
        ("584-year span, just below the overflow", False,
         {"year": 1000, "span": 584}),
        ("500-year span, mean offset 250 years", False,
         {"year": 400, "span": 500}),
        ("120-year span, mean offset 60 years", False,
         {"year": 400, "span": 120}),
    ]


def observed(p):
    import cftime
    import xarray as xr

    start = cftime.DatetimeNoLeap(p["year"], 1, 1)
    end = cftime.DatetimeNoLeap(p["year"] + p["span"], 1, 1)
    bounds = xr.DataArray([[start, end]], dims=["time", "d2"])
    return [str(value) for value in bounds.mean("d2").values]


def expected(p):
    # The arithmetic mean of two datetimes is their midpoint:
    # start + (end - start) / 2. The noleap calendar gives every year exactly
    # 365 days. Every span here is an even number of whole years, so the
    # midpoint is exactly midnight on January 1, half a span after the start.
    half_days = p["span"] * 365 // 2
    midpoint_year = p["year"] + half_days // 365
    return ["%04d-01-01 00:00:00" % midpoint_year]
