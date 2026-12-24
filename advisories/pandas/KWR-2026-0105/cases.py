"""DateOffset.rollback and subclasses with normalize=True step back one period on non-midnight on-offset dates."""
import calendar
from datetime import datetime, timedelta


def cases():
    return [
        ("MonthBegin: 1st at 12:34, normalize=True", True,
         {"offset": "MonthBegin", "n": 1, "normalize": True, "ts": "2020-04-01 12:34:00"}),
        ("MonthEnd: last day at 09:00, normalize=True", True,
         {"offset": "MonthEnd", "n": 1, "normalize": True, "ts": "2020-04-30 09:00:00"}),
        ("BusinessDay: weekday at 00:00:01, normalize=True", True,
         {"offset": "BusinessDay", "n": 1, "normalize": True, "ts": "2020-04-15 00:00:01"}),
        ("DateOffset: any date at 23:59, normalize=True", True,
         {"offset": "DateOffset", "n": 1, "normalize": True, "ts": "2020-04-15 23:59:00"}),
        ("MonthBegin: 1st at midnight, normalize=True", False,
         {"offset": "MonthBegin", "n": 1, "normalize": True, "ts": "2020-04-01 00:00:00"}),
        ("MonthBegin: 2nd at 12:34, normalize=True", False,
         {"offset": "MonthBegin", "n": 1, "normalize": True, "ts": "2020-04-02 12:34:00"}),
        ("BusinessDay: Saturday at 12:00, normalize=True", False,
         {"offset": "BusinessDay", "n": 1, "normalize": True, "ts": "2020-04-18 12:00:00"}),
        ("MonthBegin: 1st at 12:34, normalize=False", False,
         {"offset": "MonthBegin", "n": 1, "normalize": False, "ts": "2020-04-01 12:34:00"}),
    ]


def observed(p):
    from pandas import Timestamp
    import pandas.tseries.offsets as off

    cls = getattr(off, p["offset"])
    o = cls(n=p.get("n", 1), normalize=p["normalize"])
    return o.rollback(Timestamp(p["ts"])).isoformat()


def _expected_date(offset, y, m, d):
    dt = datetime(y, m, d)
    if offset in ("DateOffset", "Week"):
        return y, m, d
    if offset == "BusinessDay":
        wd = dt.weekday()
        if wd == 5:
            dt = dt - timedelta(days=1)
        elif wd == 6:
            dt = dt - timedelta(days=2)
        return dt.year, dt.month, dt.day
    if offset == "MonthBegin":
        return y, m, 1
    if offset == "MonthEnd":
        last = calendar.monthrange(y, m)[1]
        if d == last:
            return y, m, d
        pm, py = (m - 1, y) if m > 1 else (12, y - 1)
        return py, pm, calendar.monthrange(py, pm)[1]
    if offset == "SemiMonthBegin":
        return (y, m, 15) if d >= 15 else (y, m, 1)
    if offset == "QuarterBegin":
        # Default startingMonth=3 -> Mar 1, Jun 1, Sep 1, Dec 1.
        for qm in (12, 9, 6, 3):
            if m > qm or (m == qm and d >= 1):
                return y, qm, 1
        return y - 1, 12, 1
    if offset == "YearBegin":
        return y, 1, 1
    if offset == "YearEnd":
        if m == 12 and d == 31:
            return y, 12, 31
        return y - 1, 12, 31
    raise ValueError("unsupported offset: " + offset)


def expected(p):
    # rollback(dt) returns the latest on-offset date <= dt; with normalize=True the
    # result is midnight on that date, never stepping back an extra period when dt's
    # date is already on offset.
    dt = datetime.fromisoformat(p["ts"])
    ey, em, ed = _expected_date(p["offset"], dt.year, dt.month, dt.day)
    if p["normalize"]:
        res = datetime(ey, em, ed, 0, 0, 0)
    else:
        res = datetime(ey, em, ed, dt.hour, dt.minute, dt.second)
    return res.isoformat()
