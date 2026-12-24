import calendar
from datetime import datetime
import random


OFFSETS = [
    "DateOffset",
    "BusinessDay",
    "Week",
    "MonthBegin",
    "MonthEnd",
    "SemiMonthBegin",
    "QuarterBegin",
    "YearBegin",
    "YearEnd",
]


def sample(rng: random.Random):
    offset = rng.choice(OFFSETS)
    normalize = rng.choice([True, True, True, False])
    n = rng.choice([1, 1, 2, 3])
    year = rng.randint(2018, 2025)
    month = rng.choice([1, 3, 4, 6, 9, 12, rng.randint(1, 12)])
    last = calendar.monthrange(year, month)[1]
    day = rng.choice([1, 2, 15, last - 1, last, rng.randint(1, last)])
    if rng.random() < 0.3:
        hh, mm, ss = 0, 0, 0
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
    if offset == "SemiMonthBegin":
        return d in (1, 15)
    if offset == "QuarterBegin":
        return m in (3, 6, 9, 12) and d == 1
    if offset == "YearBegin":
        return m == 1 and d == 1
    if offset == "YearEnd":
        return m == 12 and d == 31
    return False


def applies(p):
    if not p["normalize"]:
        return False
    dt = datetime.fromisoformat(p["ts"])
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0:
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
