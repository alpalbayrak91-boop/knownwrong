import calendar
from datetime import datetime
import random


OFFSETS = [
    "DateOffset",
    "BusinessDay",
    "Week",
    "MonthBegin",
    "MonthEnd",
    "BMonthBegin",
    "BMonthEnd",
    "SemiMonthBegin",
    "SemiMonthEnd",
    "QuarterBegin",
    "QuarterEnd",
    "YearBegin",
    "YearEnd",
]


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


def sample(rng: random.Random):
    offset = rng.choice(OFFSETS)
    normalize = rng.choice([True, True, True, False])
    n = rng.choice([1, 1, 2, 3, 0, -1])
    year = rng.randint(2018, 2025)
    month = rng.choice([1, 3, 4, 6, 9, 12, rng.randint(1, 12)])
    last = calendar.monthrange(year, month)[1]
    fb = _first_bday(year, month)
    lb = _last_bday(year, month)
    day = rng.choice([1, fb, 2, 15, lb, last - 1, last, rng.randint(1, last)])
    time_kind = rng.choice(["midnight", "hms", "hms", "micro"])
    if time_kind == "midnight":
        ts = "%04d-%02d-%02d 00:00:00" % (year, month, day)
    elif time_kind == "micro":
        us = rng.choice([1, 500, 999999])
        ts = "%04d-%02d-%02d 00:00:00.%06d" % (year, month, day, us)
    else:
        hh, mm, ss = rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59)
        if hh == 0 and mm == 0 and ss == 0:
            ss = 1
        ts = "%04d-%02d-%02d %02d:%02d:%02d" % (year, month, day, hh, mm, ss)
    return {"offset": offset, "n": n, "normalize": normalize, "ts": ts}


def _date_on_offset(offset, y, m, d):
    if offset in ("DateOffset", "Week"):
        return True
    if offset == "BusinessDay":
        return datetime(y, m, d).weekday() < 5
    if offset == "MonthBegin":
        return d == 1
    if offset == "MonthEnd":
        return d == calendar.monthrange(y, m)[1]
    if offset == "BMonthBegin":
        return d == _first_bday(y, m)
    if offset == "BMonthEnd":
        return d == _last_bday(y, m)
    if offset == "SemiMonthBegin":
        return d in (1, 15)
    if offset == "SemiMonthEnd":
        return d in (15, calendar.monthrange(y, m)[1])
    if offset == "QuarterBegin":
        return m in (3, 6, 9, 12) and d == 1
    if offset == "QuarterEnd":
        return m in (3, 6, 9, 12) and d == calendar.monthrange(y, m)[1]
    if offset == "YearBegin":
        return m == 1 and d == 1
    if offset == "YearEnd":
        return m == 12 and d == 31
    return False


def applies(p):
    if not p["normalize"]:
        return False
    dt = datetime.fromisoformat(p["ts"])
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0 and dt.microsecond == 0:
        return False
    return _date_on_offset(p["offset"], dt.year, dt.month, dt.day)


def workaround(p):
    from pandas import Timestamp
    import pandas.tseries.offsets as off

    cls = getattr(off, p["offset"])
    ts = Timestamp(p["ts"])
    if p["normalize"]:
        return cls(n=p.get("n", 1), normalize=False).rollback(ts.normalize()).isoformat()
    return cls(n=p.get("n", 1), normalize=False).rollback(ts).isoformat()
