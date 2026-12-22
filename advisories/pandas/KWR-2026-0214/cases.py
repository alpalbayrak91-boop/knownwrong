"""The first right-closed B/C bin should contain only the initial midnight sample."""
from datetime import datetime, timedelta


def cases():
    return [
        ("B, closed right, minute data", True,
         {"start": "2020-01-31 00:00:00", "periods": 6000,
          "freq_minutes": 1, "rule": "B", "closed": "right"}),
        ("B, closed right, hourly data", True,
         {"start": "2020-02-03 00:00:00", "periods": 200,
          "freq_minutes": 60, "rule": "B", "closed": "right"}),
        ("C, closed right, minute data", True,
         {"start": "2021-01-29 00:00:00", "periods": 6000,
          "freq_minutes": 1, "rule": "C", "closed": "right"}),
        ("B, closed left", False,
         {"start": "2020-01-31 00:00:00", "periods": 6000,
          "freq_minutes": 1, "rule": "B", "closed": "left"}),
        ("D, closed right", False,
         {"start": "2020-01-31 00:00:00", "periods": 6000,
          "freq_minutes": 1, "rule": "D", "closed": "right"}),
        ("B, closed right, but only daily samples", False,
         {"start": "2020-01-31 00:00:00", "periods": 10,
          "freq_minutes": 1440, "rule": "B", "closed": "right"}),
    ]


def next_boundary(value, rule):
    value += timedelta(days=1)
    if rule != "D":
        # B and default C use Monday through Friday, with no holidays.
        while value.weekday() >= 5:
            value += timedelta(days=1)
    return value


def previous_boundary(value, rule):
    value -= timedelta(days=1)
    if rule != "D":
        while value.weekday() >= 5:
            value -= timedelta(days=1)
    return value


def expected(p):
    # The resample documentation defines right-closed bins as "(left, right]"
    # and left-closed bins as "[left, right)". Here start is itself a D/B/C
    # boundary: the first right-closed bin ends at (and includes) start, while
    # the first left-closed bin runs from start to the next boundary. last()
    # is the latest timestamp belonging to that interval.
    start = datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S")
    step = timedelta(minutes=p["freq_minutes"])
    stamps = [start + i * step for i in range(p["periods"])]

    if p["closed"] == "right":
        left = previous_boundary(start, p["rule"])
        members = [t for t in stamps if left < t <= start]
    else:
        right = next_boundary(start, p["rule"])
        members = [t for t in stamps if start <= t < right]

    return members[-1].strftime("%Y-%m-%d %H:%M:%S")


def observed(p):
    import pandas as pd

    index = pd.date_range(
        start=p["start"],
        periods=p["periods"],
        freq=str(p["freq_minutes"]) + "min",
    )
    series = pd.Series(index, index=index)
    result = series.resample(p["rule"], closed=p["closed"]).last()
    return result.iloc[0].strftime("%Y-%m-%d %H:%M:%S")
