"""MonthBegin(normalize=True).rollback skips back a month for non-midnight times on the 1st."""


def cases():
    return [
        ("1st at 12:34", True, {"ts": "2020-04-01 12:34:00"}),
        ("1st at 00:00:01", True, {"ts": "2020-04-01 00:00:01"}),
        ("1st at 23:59", True, {"ts": "2021-01-01 23:59:00"}),
        ("1st at midnight", False, {"ts": "2020-04-01 00:00:00"}),
        ("2nd at 12:34", False, {"ts": "2020-04-02 12:34:00"}),
        ("mid-month at 12:34", False, {"ts": "2020-04-15 12:34:00"}),
    ]


def observed(p):
    from pandas import Timestamp
    from pandas.tseries.offsets import MonthBegin
    return MonthBegin(normalize=True).rollback(Timestamp(p["ts"])).isoformat()


def expected(p):
    # MonthBegin.rollback(dt) returns the latest month start <= dt; with normalize=True the
    # result is additionally normalized to midnight (the issue states the rule
    # MonthBegin(normalize=True).rollback(dt) == MonthBegin().rollback(dt.normalize())).
    # So the answer is simply midnight on the 1st of the month containing dt.
    date, time = p["ts"].split(" ")
    year, month, day = (int(x) for x in date.split("-"))
    return "%04d-%02d-01T00:00:00" % (year, month)
