"""pandas: stepping backward with BusinessHour or CustomBusinessHour skips a session's exact opening time."""
from datetime import datetime, timedelta


def cases():
    return [
        ("10:00 minus 1 BusinessHour", True,
         {"ts": "2000-01-10 10:00:00", "n": 1, "op": "sub", "cls": "bh", "start": "09:00", "end": "17:00", "holidays": []}),
        ("multi-day Tue 10:00 plus BusinessHour(-9)", True,
         {"ts": "2000-01-11 10:00:00", "n": 9, "op": "radd_neg", "cls": "bh", "start": "09:00", "end": "17:00", "holidays": []}),
        ("sub-hour CustomBusinessHour with holiday", True,
         {"ts": "2000-01-11 10:30:00", "n": 9, "op": "sub", "cls": "cbh", "start": "09:30", "end": "17:30", "holidays": ["2000-01-10"]}),
        ("reflected BusinessHour(-2) + Mon 10:00 on 08:00-16:00", True,
         {"ts": "2000-01-10 10:00:00", "n": 2, "op": "add_neg", "cls": "cbh", "start": "08:00", "end": "16:00", "holidays": []}),
        ("10:30 minus 1 BusinessHour (not on opening boundary)", False,
         {"ts": "2000-01-10 10:30:00", "n": 1, "op": "sub", "cls": "bh", "start": "09:00", "end": "17:00", "holidays": []}),
        ("10:00:01 minus 1 BusinessHour (non-zero seconds)", False,
         {"ts": "2000-01-10 10:00:01", "n": 1, "op": "sub", "cls": "bh", "start": "09:00", "end": "17:00", "holidays": []}),
        ("starting at opening time 09:00 minus 8 BH", False,
         {"ts": "2000-01-11 09:00:00", "n": 8, "op": "sub", "cls": "bh", "start": "09:00", "end": "17:00", "holidays": []}),
        ("forward addition 10:00 plus 1 BusinessHour", False,
         {"ts": "2000-01-10 10:00:00", "n": 1, "op": "add_pos", "cls": "bh", "start": "09:00", "end": "17:00", "holidays": []}),
    ]


def observed(p):
    import pandas as pd
    from pandas.tseries.offsets import BusinessHour, CustomBusinessHour

    ts = pd.Timestamp(p["ts"])
    sign = 1 if p["op"] in ("sub", "add_pos") else -1
    if p["cls"] == "cbh":
        off = CustomBusinessHour(n=sign * p["n"], start=p["start"], end=p["end"], holidays=p["holidays"])
    else:
        off = BusinessHour(n=sign * p["n"], start=p["start"], end=p["end"])

    if p["op"] == "sub":
        res = ts - off
    elif p["op"] in ("radd_neg", "add_pos"):
        res = ts + off
    else:
        res = off + ts
    return res.isoformat()


def _sessions(start_s, end_s, holidays):
    sh, sm = map(int, start_s.split(":"))
    eh, em = map(int, end_s.split(":"))
    hol = {datetime.strptime(h, "%Y-%m-%d").date() for h in holidays}
    base = datetime(2000, 1, 1)
    out = []
    for delta in range(25):
        d = (base + timedelta(days=delta)).date()
        if d.weekday() < 5 and d not in hol:
            out.append((datetime(d.year, d.month, d.day, sh, sm), datetime(d.year, d.month, d.day, eh, em)))
    return out


def expected(p):
    ts = datetime.fromisoformat(p["ts"])
    sessions = _sessions(p["start"], p["end"], p["holidays"])
    rem = p["n"] * 3600

    if p["op"] == "add_pos":
        for s_dt, e_dt in sessions:
            if ts < e_dt:
                cur = ts if ts >= s_dt else s_dt
                avail = int((e_dt - cur).total_seconds())
                if rem < avail:
                    return (cur + timedelta(seconds=rem)).isoformat()
                rem -= avail
        raise AssertionError("out of session range")

    started_outside = not any(s_dt < ts < e_dt for s_dt, e_dt in sessions)
    for s_dt, e_dt in reversed(sessions):
        if rem == 0 and e_dt <= ts:
            return e_dt.isoformat()
        if ts > s_dt:
            cur = ts if ts <= e_dt else e_dt
            avail = int((cur - s_dt).total_seconds())
            if rem < avail:
                return (cur - timedelta(seconds=rem)).isoformat()
            if rem == avail:
                if started_outside:
                    rem = 0
                    continue
                return s_dt.isoformat()
            rem -= avail
    raise AssertionError("out of session range")
