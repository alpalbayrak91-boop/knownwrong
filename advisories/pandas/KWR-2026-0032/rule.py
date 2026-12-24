from datetime import datetime, timedelta
import random


def _build_sessions(start_s, end_s, holidays):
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


def sample(rng: random.Random):
    cls = rng.choice(["bh", "cbh"])
    start_s, end_s = rng.choice([
        ("09:00", "17:00"),
        ("08:00", "16:00"),
        ("09:30", "17:30"),
        ("10:00", "16:00"),
        ("09:15", "17:45"),
    ])
    holidays = ["2000-01-10"] if (cls == "cbh" and rng.random() < 0.35) else []
    op = rng.choice(["sub", "radd_neg", "add_neg", "sub", "add_pos"])

    sessions = _build_sessions(start_s, end_s, holidays)
    idx = rng.randint(4, 9)
    s_dt, e_dt = sessions[idx]
    dur_hours = int((e_dt - s_dt).total_seconds() // 3600)

    mode = rng.choice(["boundary_same", "boundary_multi", "inside_off", "inside_sec", "at_open", "outside"])
    if mode == "boundary_same":
        h_in = rng.randint(1, dur_hours - 1)
        ts = s_dt + timedelta(hours=h_in)
        n = h_in
    elif mode == "boundary_multi":
        h_in = rng.randint(1, dur_hours - 1)
        ts = s_dt + timedelta(hours=h_in)
        n = h_in + dur_hours * rng.choice([1, 2])
    elif mode == "inside_off":
        mins = rng.choice([15, 30, 45, 75, 120, 150])
        ts = s_dt + timedelta(minutes=mins)
        n = rng.randint(1, dur_hours + 3)
    elif mode == "inside_sec":
        h_in = rng.randint(1, dur_hours - 1)
        ts = s_dt + timedelta(hours=h_in, seconds=rng.choice([1, 5, 30]))
        n = h_in + dur_hours * rng.choice([0, 1])
    elif mode == "at_open":
        ts = s_dt
        n = rng.choice([1, 2, dur_hours])
    else:
        ts = e_dt + timedelta(minutes=rng.choice([0, 30, 60]))
        n = rng.choice([1, 2, dur_hours])

    return {
        "ts": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "n": n,
        "op": op,
        "cls": cls,
        "start": start_s,
        "end": end_s,
        "holidays": holidays,
    }


def applies(p):
    if p["op"] == "add_pos" or p["n"] <= 0:
        return False
    ts = datetime.fromisoformat(p["ts"])
    sessions = _build_sessions(p["start"], p["end"], p["holidays"])
    active = next(((s_dt, e_dt) for s_dt, e_dt in sessions if s_dt < ts < e_dt), None)
    if active is None:
        return False
    s_dt, e_dt = active
    elapsed = (ts - s_dt).total_seconds()
    session_len = (e_dt - s_dt).total_seconds()
    total_back = p["n"] * 3600
    return total_back >= elapsed and (total_back - elapsed) % session_len == 0


def workaround(p):
    import pandas as pd
    from pandas.tseries.offsets import BusinessHour, CustomBusinessHour

    ts = pd.Timestamp(p["ts"])
    ns = pd.Timedelta(nanoseconds=1)
    sign = 1 if p["op"] == "sub" else -1
    if p["cls"] == "cbh":
        off = CustomBusinessHour(n=sign * p["n"], start=p["start"], end=p["end"], holidays=p["holidays"])
    else:
        off = BusinessHour(n=sign * p["n"], start=p["start"], end=p["end"])

    shifted = ts + ns
    if p["op"] == "sub":
        res = shifted - off
    elif p["op"] == "radd_neg":
        res = shifted + off
    else:
        res = off + shifted
    return (res - ns).isoformat()
