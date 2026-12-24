"""period_asfreq_arr ignored array strides, reading ordinals[i] instead of ordinals[i * increment]."""
from datetime import date, datetime, timedelta


def cases():
    return [
        ("B freq, stride 2, PeriodIndex", True, {
            "container": "PeriodIndex", "freq": "B", "start": "2021-10-18", "periods": 9, "step": 2, "how": "start",
        }),
        ("D freq, stride 2, PeriodArray", True, {
            "container": "PeriodArray", "freq": "D", "start": "2021-10-18", "periods": 9, "step": 2, "how": "start",
        }),
        ("h freq, stride 3, Series.dt", True, {
            "container": "Series", "freq": "h", "start": "2021-10-18", "periods": 10, "step": 3, "how": "start",
        }),
        ("B freq, stride 2, PeriodIndex how=end", True, {
            "container": "PeriodIndex", "freq": "B", "start": "2021-10-18", "periods": 8, "step": 2, "how": "end",
        }),
        ("M freq, stride 2, PeriodIndex how=end", False, {
            "container": "PeriodIndex", "freq": "M", "start": "2021-01-01", "periods": 8, "step": 2, "how": "end",
        }),
        ("B freq, stride 1 (contiguous)", False, {
            "container": "PeriodIndex", "freq": "B", "start": "2021-10-18", "periods": 9, "step": 1, "how": "start",
        }),
        ("D freq, stride 2, length 1 after slice", False, {
            "container": "PeriodIndex", "freq": "D", "start": "2021-10-18", "periods": 2, "step": 2, "how": "start",
        }),
        ("M freq, stride 1 (contiguous)", False, {
            "container": "Series", "freq": "M", "start": "2021-01-01", "periods": 5, "step": 1, "how": "start",
        }),
    ]


def _add_months(year, month, delta):
    total = year * 12 + (month - 1) + delta
    return total // 12, total % 12 + 1


def _last_day_of_month(year, month):
    ny, nm = _add_months(year, month, 1)
    return date(ny, nm, 1) - timedelta(days=1)


def _gen_periods(start_iso, periods, freq):
    d0 = date.fromisoformat(start_iso)
    out = []
    if freq == "B":
        cur = d0
        while len(out) < periods:
            if cur.weekday() < 5:
                out.append((cur, "B"))
            cur += timedelta(days=1)
    elif freq == "D":
        for i in range(periods):
            out.append((d0 + timedelta(days=i), "D"))
    elif freq == "h":
        dt0 = datetime(d0.year, d0.month, d0.day)
        for i in range(periods):
            out.append((dt0 + timedelta(hours=i), "h"))
    elif freq == "min":
        dt0 = datetime(d0.year, d0.month, d0.day)
        for i in range(periods):
            out.append((dt0 + timedelta(minutes=i), "min"))
    elif freq == "M":
        for i in range(periods):
            y, m = _add_months(d0.year, d0.month, i)
            out.append((date(y, m, 1), "M"))
    elif freq == "W":
        # pandas period_range(..., freq='W') weeks end on Sunday, start on Monday
        monday = d0 - timedelta(days=d0.weekday())
        for i in range(periods):
            out.append((monday + timedelta(days=7 * i), "W"))
    else:
        raise ValueError(freq)
    return out


def observed(p):
    import pandas as pd

    pi = pd.period_range(p["start"], periods=p["periods"], freq=p["freq"])
    sl = slice(None, None, p["step"])
    if p["container"] == "PeriodIndex":
        res = pi[sl].to_timestamp(how=p["how"])
    elif p["container"] == "PeriodArray":
        res = pi.array[sl].to_timestamp(how=p["how"])
    elif p["container"] == "Series":
        res = pd.Series(pi)[sl].dt.to_timestamp(how=p["how"])
    else:
        raise ValueError(p["container"])
    return [ts.isoformat() for ts in res]


def expected(p):
    items = _gen_periods(p["start"], p["periods"], p["freq"])[::p["step"]]
    how = p["how"]
    out = []
    for val, freq in items:
        if how == "start":
            if freq in ("h", "min"):
                out.append(val.isoformat())
            else:
                out.append(val.isoformat() + "T00:00:00")
        else:
            if freq in ("B", "D"):
                out.append(val.isoformat() + "T23:59:59.999999999")
            elif freq == "h":
                out.append(val.replace(minute=59, second=59).isoformat() + ".999999999")
            elif freq == "min":
                out.append(val.replace(second=59).isoformat() + ".999999999")
            elif freq == "M":
                end_d = _last_day_of_month(val.year, val.month)
                out.append(end_d.isoformat() + "T23:59:59.999999999")
            elif freq == "W":
                end_d = val + timedelta(days=6)
                out.append(end_d.isoformat() + "T23:59:59.999999999")
            else:
                raise ValueError(freq)
    return out
