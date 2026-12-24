"""Condition and workaround for KWR-2026-0115."""
from datetime import datetime, timedelta

_UNIT_SECONDS = {"s": 1, "min": 60, "h": 3600, "D": 86400}


def _parse_freq(freq_str):
    for code in ("min", "s", "h", "D"):
        if freq_str.endswith(code):
            return code, int(freq_str[:-len(code)] or 1)
    raise ValueError(freq_str)


def _floor_dt(dt_str, code):
    fmt = "%Y-%m-%d %H:%M:%S" if len(dt_str) > 16 else "%Y-%m-%d %H:%M"
    dt = datetime.strptime(dt_str, fmt)
    if code == "D":
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)
    if code == "h":
        return dt.replace(minute=0, second=0, microsecond=0)
    if code == "min":
        return dt.replace(second=0, microsecond=0)
    return dt.replace(microsecond=0)


def sample(rng):
    mode = rng.choice(["start_periods", "end_periods", "start_end"])
    code = rng.choice(["s", "min", "h", "D"])
    mult = rng.choice([1, 2, 3, 5, 15, 30])
    freq = f"{mult}{code}"
    pass_freq = rng.choice([False, False, True])

    base = datetime(2002, 1, 1, 0, 0, 0) + timedelta(
        days=rng.randint(0, 60),
        hours=rng.choice([0, 0, 6, 12]),
        minutes=rng.choice([0, 0, 15]),
    )
    fmt = "%Y-%m-%d %H:%M:%S" if code == "s" else "%Y-%m-%d %H:%M"

    if mode == "start_periods":
        periods = rng.choice([0, 1, 2, 3, 4, 5])
        return {
            "mode": mode,
            "start": base.strftime(fmt),
            "freq": freq,
            "periods": periods,
            "pass_freq": pass_freq,
        }
    if mode == "end_periods":
        periods = rng.choice([0, 1, 2, 3, 4, 5])
        return {
            "mode": mode,
            "end": base.strftime(fmt),
            "freq": freq,
            "periods": periods,
            "pass_freq": pass_freq,
        }
    if code == "D" and rng.random() < 0.2:
        base = base.replace(hour=2, minute=0)
        end_dt = base.replace(hour=14, minute=30)
    else:
        span_units = rng.choice([0, 1, mult, mult * 2, mult * 3 + 1])
        end_dt = base + timedelta(seconds=span_units * _UNIT_SECONDS[code])
    return {
        "mode": mode,
        "start": base.strftime(fmt),
        "end": end_dt.strftime(fmt),
        "freq": freq,
        "pass_freq": pass_freq,
    }


def applies(p):
    if p.get("pass_freq"):
        return False
    code, mult = _parse_freq(p["freq"])
    if mult <= 1:
        return False
    mode = p.get("mode", "start_periods")
    if mode in ("start_periods", "end_periods"):
        return p["periods"] >= 2
    return _floor_dt(p["end"], code) > _floor_dt(p["start"], code)


def workaround(p):
    import pandas as pd

    mode = p.get("mode", "start_periods")
    kw = {}
    if mode in ("start_periods", "start_end"):
        kw["start"] = pd.Period(p["start"], freq=p["freq"])
    if mode in ("end_periods", "start_end"):
        kw["end"] = pd.Period(p["end"], freq=p["freq"])
    if mode in ("start_periods", "end_periods"):
        kw["periods"] = p["periods"]
    kw["freq"] = (kw.get("start") or kw.get("end")).freq
    idx = pd.period_range(**kw)
    return [ts.isoformat() for ts in idx.to_timestamp()]
