"""Mixed Timestamp/date targets make DatetimeIndex.get_indexer miss present dates."""
import datetime


def cases():
    return [
        ("mixed Timestamp and date, April", True,
         {"start": "2020-04-20", "periods": 5,
          "targets": [["ts", "2020-04-20"], ["date", "2020-04-21"]]}),
        ("mixed Timestamp and date, May", True,
         {"start": "2020-05-04", "periods": 5,
          "targets": [["ts", "2020-05-04"], ["date", "2020-05-05"]]}),
        ("mixed Timestamp and date, June", True,
         {"start": "2020-06-01", "periods": 5,
          "targets": [["ts", "2020-06-01"], ["date", "2020-06-02"]]}),
        ("only date objects", False,
         {"start": "2020-04-20", "periods": 5,
          "targets": [["date", "2020-04-20"], ["date", "2020-04-21"]]}),
        ("only Timestamp objects", False,
         {"start": "2020-04-20", "periods": 5,
          "targets": [["ts", "2020-04-20"], ["ts", "2020-04-21"]]}),
        ("only builtin datetime objects", False,
         {"start": "2020-04-20", "periods": 5,
          "targets": [["dt", "2020-04-20"], ["dt", "2020-04-21"]]}),
    ]


def observed(p):
    import pandas as pd

    idx = pd.bdate_range(p["start"], periods=p["periods"])
    targets = []
    for kind, text in p["targets"]:
        if kind == "ts":
            targets.append(pd.Timestamp(text))
        elif kind == "dt":
            targets.append(datetime.datetime.strptime(text, "%Y-%m-%d"))
        else:
            targets.append(datetime.date.fromisoformat(text))
    return [int(value) for value in idx.get_indexer(targets)]


def expected(p):
    # The documented result contains each target's matching index position, with
    # "missing values in the target ... marked by -1". A date target is coerced to
    # midnight on that day. bdate_range counts Monday-Friday dates, so construct
    # those calendar days directly and look up each target's position.
    day = datetime.date.fromisoformat(p["start"])
    index_days = []
    while len(index_days) < p["periods"]:
        if day.weekday() < 5:
            index_days.append(day.isoformat())
        day += datetime.timedelta(days=1)

    return [
        index_days.index(text) if text in index_days else -1
        for _, text in p["targets"]
    ]
