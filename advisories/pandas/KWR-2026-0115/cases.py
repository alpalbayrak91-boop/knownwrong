"""pandas.period_range ignores the multiplier in Period start/end freq when freq is omitted."""
from datetime import datetime, timedelta


def cases():
    return [
        ("start+periods 30min, no freq", True,
         {"mode": "start_periods", "start": "2002-01-01 00:00", "freq": "30min", "periods": 5}),
        ("end+periods 2h, no freq", True,
         {"mode": "end_periods", "end": "2002-01-01 08:00", "freq": "2h", "periods": 4}),
        ("start+end 5D, no freq", True,
         {"mode": "start_end", "start": "2002-01-01 00:00", "end": "2002-01-20 00:00", "freq": "5D"}),
        ("start+periods 30min, freq passed explicitly", False,
         {"mode": "start_periods", "start": "2002-01-01 00:00", "freq": "30min", "periods": 5, "pass_freq": True}),
        ("start+periods 30min, single period", False,
         {"mode": "start_periods", "start": "2002-01-01 00:00", "freq": "30min", "periods": 1}),
        ("start+periods unit freq 1min, no freq", False,
         {"mode": "start_periods", "start": "2002-01-01 00:00", "freq": "1min", "periods": 5}),
        ("start+end same period 5D, no freq", False,
         {"mode": "start_end", "start": "2002-01-01 00:00", "end": "2002-01-01 00:00", "freq": "5D"}),
    ]


def _parse_freq(freq_str):
    for code in ("min", "s", "h", "D"):
        if freq_str.endswith(code):
            mult = int(freq_str[:-len(code)] or 1)
            return code, mult
    raise ValueError(freq_str)


def _floor_dt(dt, code):
    if code == "D":
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)
    if code == "h":
        return dt.replace(minute=0, second=0, microsecond=0)
    if code == "min":
        return dt.replace(second=0, microsecond=0)
    return dt.replace(microsecond=0)


def observed(p):
    import pandas as pd

    mode = p.get("mode", "start_periods")
    kw = {}
    if mode in ("start_periods", "start_end"):
        kw["start"] = pd.Period(p["start"], freq=p["freq"])
    if mode in ("end_periods", "start_end"):
        kw["end"] = pd.Period(p["end"], freq=p["freq"])
    if mode in ("start_periods", "end_periods"):
        kw["periods"] = p["periods"]
    if p.get("pass_freq"):
        kw["freq"] = (kw.get("start") or kw.get("end")).freq
    idx = pd.period_range(**kw)
    return [ts.isoformat() for ts in idx.to_timestamp()]


def expected(p):
    unit_seconds = {"s": 1, "min": 60, "h": 3600, "D": 86400}
    code, mult = _parse_freq(p["freq"])
    step = timedelta(seconds=mult * unit_seconds[code])
    mode = p.get("mode", "start_periods")
    fmt = "%Y-%m-%d %H:%M:%S" if len((p.get("start") or p.get("end"))) > 16 else "%Y-%m-%d %H:%M"

    if mode == "start_periods":
        t0 = _floor_dt(datetime.strptime(p["start"], fmt), code)
        return [(t0 + i * step).isoformat() for i in range(p["periods"])]
    if mode == "end_periods":
        t_end = _floor_dt(datetime.strptime(p["end"], fmt), code)
        n = p["periods"]
        return [(t_end - (n - 1 - i) * step).isoformat() for i in range(n)]
    t0 = _floor_dt(datetime.strptime(p["start"], fmt), code)
    t1 = _floor_dt(datetime.strptime(p["end"], fmt), code)
    out = []
    cur = t0
    while cur <= t1:
        out.append(cur.isoformat())
        cur += step
    return out
