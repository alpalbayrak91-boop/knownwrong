"""DateOffset.rollback and subclasses with normalize=True step back one period on non-midnight on-offset dates."""
import calendar
from datetime import datetime, timedelta


def cases():
    return [
        ("MonthBegin: 1st at 12:34, normalize=True", True,
         {"offset": "MonthBegin", "n": 1, "normalize": True, "ts": "2020-04-01 12:34:00"}),
        ("MonthEnd: last day at 09:00, normalize=True", True,
         {"offset": "MonthEnd", "n": 1, "normalize": True, "ts": "2020-04-30 09:00:00"}),
        ("BMonthEnd: last weekday at 00:00:00.000001, normalize=True", True,
         {"offset": "BMonthEnd", "n": 1, "normalize": True, "ts": "2021-09-30 00:00:00.000001"}),
        ("QuarterEnd: Mar 31 at 08:00, normalize=True", True,
         {"offset": "QuarterEnd", "n": 1, "normalize": True, "ts": "2021-03-31 08:00:00"}),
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


def _first_bday(y, m):
    wd = datetime(y, m, 1).weekday()
    return 1 if wd < 5 else 1 + (7 - wd)


def _last_bday(y, m):
    last = calendar.monthrange(y, m)[1]
    wd = datetime(y, m, last).weekday()
    if wd == 5:
        return last - 1
    if wd == 6:
        return last - 2
    return last


def _prev_month(y, m):
    return (y, m - 1) if m > 1 else (y - 1, 12)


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
        py, pm = _prev_month(y, m)
        return py, pm, calendar.monthrange(py, pm)[1]
    if offset == "BMonthBegin":
        fb = _first_bday(y, m)
        if d >= fb:
            return y, m, fb
        py, pm = _prev_month(y, m)
        return py, pm, _first_bday(py, pm)
    if offset == "BMonthEnd":
        lb = _last_bday(y, m)
        if d >= lb:
            return y, m, lb
        py, pm = _prev_month(y, m)
        return py, pm, _last_bday(py, pm)
    if offset == "SemiMonthBegin":
        return (y, m, 15) if d >= 15 else (y, m, 1)
    if offset == "SemiMonthEnd":
        last = calendar.monthrange(y, m)[1]
        if d == last:
            return y, m, last
        if d >= 15:
            return y, m, 15
        py, pm = _prev_month(y, m)
        return py, pm, calendar.monthrange(py, pm)[1]
    if offset == "QuarterBegin":
        # Default startingMonth=3 -> Mar 1, Jun 1, Sep 1, Dec 1.
        for qm in (12, 9, 6, 3):
            if m > qm or (m == qm and d >= 1):
                return y, qm, 1
        return y - 1, 12, 1
    if offset == "QuarterEnd":
        # Default startingMonth=3 -> Mar 31, Jun 30, Sep 30, Dec 31.
        for qm in (12, 9, 6, 3):
            qlast = calendar.monthrange(y, qm)[1]
            if m > qm or (m == qm and d == qlast):
                return y, qm, qlast
        return y - 1, 12, 31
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
        res = datetime(ey, em, ed, dt.hour, dt.minute, dt.second, dt.microsecond)
    return res.isoformat()
