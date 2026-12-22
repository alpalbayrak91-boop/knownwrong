"""pandas: Timestamp - BusinessHour skips the opening time and lands on the previous close."""
from datetime import datetime, timedelta


def cases():
    return [
        ("10:00 minus 1 BH", True, {"ts": "2000-01-10 10:00", "n": 1, "start": "09:00", "end": "17:00"}),
        ("11:00 minus 2 BH", True, {"ts": "2000-01-10 11:00", "n": 2, "start": "09:00", "end": "17:00"}),
        ("09:00 minus 1 BH, custom 08:00-16:00", True, {"ts": "2000-01-10 09:00", "n": 1, "start": "08:00", "end": "16:00"}),
        ("10:30 minus 1 BH (not on the boundary)", False, {"ts": "2000-01-10 10:30", "n": 1, "start": "09:00", "end": "17:00"}),
        ("10:00 minus 1 BH, custom 08:00-16:00 (not on the boundary)", False, {"ts": "2000-01-10 10:00", "n": 1, "start": "08:00", "end": "16:00"}),
        ("10:00 plus 1 BH (addition is unaffected)", False, {"ts": "2000-01-10 10:00", "n": -1, "start": "09:00", "end": "17:00"}),
    ]


def observed(p):
    import pandas as pd
    from pandas.tseries.offsets import CustomBusinessHour
    off = CustomBusinessHour(start=p["start"], end=p["end"])
    ts = pd.Timestamp(p["ts"])
    if p["n"] < 0:
        return (ts + off * (-p["n"])).isoformat()
    return (ts - off * p["n"]).isoformat()


def expected(p):
    # Business hours are the interval [start, end) on weekdays; stepping back n business
    # hours from a timestamp inside that interval moves back n hours, and if that would
    # fall before the opening time it continues from the previous weekday's closing time.
    # Landing exactly on the opening time is a valid result and must not be skipped.
    ts = datetime.strptime(p["ts"], "%Y-%m-%d %H:%M")
    start = datetime.strptime(p["start"], "%H:%M").time()
    end = datetime.strptime(p["end"], "%H:%M").time()
    n = p["n"]

    def is_bday(d):
        return d.weekday() < 5

    def open_at(d):
        return datetime.combine(d, start)

    def close_at(d):
        return datetime.combine(d, end)

    if n < 0:  # addition: move forward n business hours
        cur = ts
        for _ in range(-n):
            cur = cur + timedelta(hours=1)
            if cur.time() >= end:
                d = cur.date() + timedelta(days=1)
                while not is_bday(d):
                    d += timedelta(days=1)
                cur = open_at(d)
        return cur.isoformat()

    cur = ts
    for _ in range(n):
        cur = cur - timedelta(hours=1)
        if cur.time() < start:
            d = cur.date() - timedelta(days=1)
            while not is_bday(d):
                d -= timedelta(days=1)
            cur = close_at(d)
    return cur.isoformat()
