"""Strided business-day PeriodIndex.to_timestamp collapses gaps between periods."""
from datetime import date, timedelta


def cases():
    return [
        ("issue example, every other business day", True,
         {"start": "2021-10-18", "periods": 9, "step": 2}),
        ("every other business day across year boundary", True,
         {"start": "2021-12-20", "periods": 9, "step": 2}),
        ("longer every-other-business-day slice", True,
         {"start": "2022-03-07", "periods": 11, "step": 2}),
        ("same range without a stride", False,
         {"start": "2021-10-18", "periods": 9, "step": 1}),
        ("contiguous business days across a weekend", False,
         {"start": "2021-10-15", "periods": 5, "step": 1}),
        ("contiguous business days across year boundary", False,
         {"start": "2021-12-30", "periods": 5, "step": 1}),
    ]


def observed(p):
    import pandas as pd

    dates = pd.date_range(p["start"], periods=p["periods"], freq="B")
    periods = dates.to_period()[::p["step"]]
    return [timestamp.isoformat() for timestamp in periods.to_timestamp()]


def expected(p):
    # pandas documents the default how="start" as selecting the start time of
    # each period. A B period covers one Monday-Friday date and starts at
    # midnight on that date. Independently generate date_range's weekdays and
    # then apply the same slice.
    current = date.fromisoformat(p["start"])
    business_days = []
    while len(business_days) < p["periods"]:
        if current.weekday() < 5:
            business_days.append(current)
        current += timedelta(days=1)

    selected = business_days[::p["step"]]
    return [day.isoformat() + "T00:00:00" for day in selected]
