"""pandas.period_range ignores the multiplier in the start Period's freq when freq is omitted (GH#53687)."""
from datetime import datetime, timedelta


def cases():
    return [
        ("30min start, no freq", True, {"start": "2002-01-01 00:00", "freq": "30min", "periods": 5}),
        ("2h start, no freq", True, {"start": "2002-01-01 00:00", "freq": "2h", "periods": 4}),
        ("5D start, no freq", True, {"start": "2002-01-01 00:00", "freq": "5D", "periods": 4}),
        ("30min start, freq passed explicitly", False, {"start": "2002-01-01 00:00", "freq": "30min", "periods": 5, "pass_freq": True}),
        ("30min start, single period", False, {"start": "2002-01-01 00:00", "freq": "30min", "periods": 1}),
        ("unit freq 1min, no freq", False, {"start": "2002-01-01 00:00", "freq": "1min", "periods": 5}),
        ("unit freq D, no freq", False, {"start": "2002-01-01 00:00", "freq": "D", "periods": 4}),
    ]


def observed(p):
    import pandas as pd
    start = pd.Period(p["start"], freq=p["freq"])
    if p.get("pass_freq"):
        idx = pd.period_range(start=start, periods=p["periods"], freq=start.freq)
    else:
        idx = pd.period_range(start=start, periods=p["periods"])
    return [ts.isoformat() for ts in idx.to_timestamp()]


def expected(p):
    # Documented rule of period_range: "If freq is omitted, the resulting PeriodIndex will
    # have the frequency of the start and end Period objects." So the range steps by the
    # period's own frequency, i.e. by the multiple of the base unit encoded in `freq`.
    unit_seconds = {"min": 60, "h": 3600, "D": 86400}
    if p["freq"].endswith("min"):
        code, n = "min", int(p["freq"][:-3] or 1)
    else:
        code, n = p["freq"][-1], int(p["freq"][:-1] or 1)
    step = timedelta(seconds=n * unit_seconds[code])
    t0 = datetime.strptime(p["start"], "%Y-%m-%d %H:%M")
    return [(t0 + i * step).isoformat() for i in range(p["periods"])]
