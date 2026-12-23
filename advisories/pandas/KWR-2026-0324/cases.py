"""Right-closed business-day resampling must not move bin edges by one day."""
from datetime import datetime, timedelta


def cases():
    return [
        ("Friday start, right-closed across a weekend", True,
         {"start": "2020-01-31", "periods": 6000, "closed": "right"}),
        ("Thursday start, right-closed across leap-day weekend", True,
         {"start": "2020-02-27", "periods": 6000, "closed": "right"}),
        ("Monday start, right-closed across New Year", True,
         {"start": "2019-12-30", "periods": 6000, "closed": "right"}),
        ("Same weekend data, left-closed bins", False,
         {"start": "2020-01-31", "periods": 6000, "closed": "left"}),
        ("Same leap-day data, left-closed bins", False,
         {"start": "2020-02-27", "periods": 6000, "closed": "left"}),
        ("Same New Year data, left-closed bins", False,
         {"start": "2019-12-30", "periods": 6000, "closed": "left"}),
    ]


def observed(p):
    import pandas as pd

    index = pd.date_range(start=p["start"], periods=p["periods"], freq="1min")
    frame = pd.DataFrame({"value": [1] * len(index)}, index=index)
    result = frame.resample("B", closed=p["closed"]).count()
    return [
        [label.isoformat(), int(value)]
        for label, value in result["value"].items()
    ]


def expected(p):
    # pandas documents closed as "Which side of bin interval is closed". With
    # the default left labels, right-closed B bins are
    # (previous business day, business day], whereas left-closed bins are
    # [business day, next business day). Thus midnight on a business day belongs
    # to the preceding label only when closed="right". B skips weekends here;
    # it does not imply a holiday calendar.
    start = datetime.fromisoformat(p["start"])
    counts = {}
    for i in range(p["periods"]):
        stamp = start + timedelta(minutes=i)
        day = stamp.replace(hour=0, minute=0, second=0, microsecond=0)
        if p["closed"] == "right" and stamp == day:
            day -= timedelta(days=1)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
        counts[day] = counts.get(day, 0) + 1
    return [
        [day.isoformat(), count]
        for day, count in counts.items()
    ]
