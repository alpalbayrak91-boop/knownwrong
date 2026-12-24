"""pandas time-based rolling() treats window size as nanoseconds on non-ns datetime index or 'on' column."""
import math


def cases():
    return [
        ("max, unit s, 4D window", True,
         {"unit": "s", "window_days": 4, "days": 10, "op": "max", "container": "series", "win_type": "timedelta", "tz": None}),
        ("sum, unit ms, 2D window, df on=", True,
         {"unit": "ms", "window_days": 2, "days": 8, "op": "sum", "container": "df_on", "win_type": "str", "tz": None}),
        ("mean, unit us, 3D window, tz UTC", True,
         {"unit": "us", "window_days": 3, "days": 10, "op": "mean", "container": "df_index", "win_type": "str", "tz": "UTC"}),
        ("max, unit ns, 4D window", False,
         {"unit": "ns", "window_days": 4, "days": 10, "op": "max", "container": "series", "win_type": "timedelta", "tz": None}),
        ("sum, unit ns, 2D window", False,
         {"unit": "ns", "window_days": 2, "days": 8, "op": "sum", "container": "df_on", "win_type": "str", "tz": None}),
        ("max, unit s, 20D window covers everything", False,
         {"unit": "s", "window_days": 20, "days": 10, "op": "max", "container": "series", "win_type": "timedelta", "tz": None}),
    ]


def _values_for(op, days):
    if days == 0:
        return []
    if op == "min":
        return [0.0] + [1.0] * (days - 1)
    if op == "median":
        k = min(3, days)
        return [10.0] * k + [0.0] * (days - k)
    return [1.0] + [0.0] * (days - 1)


def expected(p):
    # Daily timestamps from 2023-01-01; left-open, right-closed window of W days covers (d - W, d],
    # i.e. indices [max(0, i - W + 1), i + 1).
    days = p["days"]
    w = p["window_days"]
    op = p["op"]
    values = _values_for(op, days)
    out = []
    for i in range(days):
        lo = max(0, i - w + 1)
        chunk = values[lo:i + 1]
        n = len(chunk)
        if op == "max":
            out.append(max(chunk))
        elif op == "min":
            out.append(min(chunk))
        elif op == "sum":
            out.append(float(sum(chunk)))
        elif op == "mean":
            out.append(sum(chunk) / n)
        elif op == "count":
            out.append(float(n))
        elif op == "std":
            if n < 2:
                out.append(None)
            else:
                m = sum(chunk) / n
                out.append(math.sqrt(sum((x - m) ** 2 for x in chunk) / (n - 1)))
        elif op == "var":
            if n < 2:
                out.append(None)
            else:
                m = sum(chunk) / n
                out.append(sum((x - m) ** 2 for x in chunk) / (n - 1))
        elif op == "median":
            s = sorted(chunk)
            mid = n // 2
            out.append(s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0)
    return out


def _apply_rolling(r, op):
    return getattr(r, op)()


def observed(p):
    import pandas as pd
    dates = pd.date_range("2023-01-01", periods=p["days"], freq="1D", tz=p.get("tz"))
    if p["unit"] != "ns":
        dates = dates.as_unit(p["unit"])
    vals = _values_for(p["op"], p["days"])
    win = pd.Timedelta(days=p["window_days"]) if p.get("win_type", "timedelta") == "timedelta" else f"{p['window_days']}D"
    container = p.get("container", "series")
    if container == "series":
        obj = pd.Series(vals, index=dates, dtype="float64")
        res = _apply_rolling(obj.rolling(win), p["op"])
    elif container == "df_index":
        obj = pd.DataFrame({"x": vals}, index=dates, dtype="float64")
        res = _apply_rolling(obj.rolling(win), p["op"])["x"]
    else:
        obj = pd.DataFrame({"ts": dates, "x": pd.Series(vals, dtype="float64")})
        res = _apply_rolling(obj.rolling(win, on="ts"), p["op"])["x"]
    return [None if (v != v) else float(v) for v in res.tolist()]
