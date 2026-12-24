"""Non-nano DatetimeIndex or Series loses sub-unit CustomBusinessMonth offset precision."""
import calendar
import datetime


def cases():
    return [
        ("MonthBegin, second index, 1 ns offset", True,
         {"offset": "CustomBusinessMonthBegin", "unit": "s", "ns": 1}),
        ("MonthEnd, second index, 1 ns offset", True,
         {"offset": "CustomBusinessMonthEnd", "unit": "s", "ns": 1}),
        ("MonthEnd, millisecond index, 500 us offset", True,
         {"offset": "CustomBusinessMonthEnd", "unit": "ms", "ns": 500_000}),
        ("MonthBegin, microsecond Series, 1 ns offset", True,
         {"offset": "CustomBusinessMonthBegin", "unit": "us", "ns": 1, "container": "series"}),
        ("MonthBegin, nanosecond index keeps 1 ns", False,
         {"offset": "CustomBusinessMonthBegin", "unit": "ns", "ns": 1}),
        ("MonthEnd, whole-second offset on second index", False,
         {"offset": "CustomBusinessMonthEnd", "unit": "s", "ns": 10 ** 9}),
        ("MonthBegin, whole-millisecond offset on millisecond index", False,
         {"offset": "CustomBusinessMonthBegin", "unit": "ms", "ns": 10 ** 6}),
    ]


def observed(p):
    import pandas as pd

    date_str = p.get("date", "2016-01-01")
    dti = pd.DatetimeIndex([date_str]).as_unit(p["unit"])
    if p.get("tz"):
        dti = dti.tz_localize(p["tz"])
    obj = pd.Series(dti) if p.get("container") == "series" else dti
    n = p.get("n", 1)
    offset = getattr(pd.offsets, p["offset"])(
        n=n,
        offset=pd.Timedelta(p["ns"], unit="ns"),
    )
    result = (obj - offset) if p.get("op") == "sub" else (obj + offset)
    val = result.iloc[0] if p.get("container") == "series" else result[0]
    return int(val.as_unit("ns").value)


def _step_cbm(date_val, kind, steps):
    one_day = datetime.timedelta(days=1)
    d = date_val
    direction = 1 if steps > 0 else -1
    for _ in range(abs(steps)):
        if kind == "CustomBusinessMonthBegin":
            if direction > 0:
                first_b = datetime.date(d.year, d.month, 1)
                while first_b.weekday() >= 5:
                    first_b += one_day
                if d < first_b:
                    d = first_b
                else:
                    y = d.year + (d.month == 12)
                    m = d.month % 12 + 1
                    d = datetime.date(y, m, 1)
                    while d.weekday() >= 5:
                        d += one_day
            else:
                first_b = datetime.date(d.year, d.month, 1)
                while first_b.weekday() >= 5:
                    first_b += one_day
                if d > first_b:
                    d = first_b
                else:
                    y = d.year - (d.month == 1)
                    m = 12 if d.month == 1 else d.month - 1
                    d = datetime.date(y, m, 1)
                    while d.weekday() >= 5:
                        d += one_day
        else:
            last_day = calendar.monthrange(d.year, d.month)[1]
            last_b = datetime.date(d.year, d.month, last_day)
            while last_b.weekday() >= 5:
                last_b -= one_day
            if direction > 0:
                if d < last_b:
                    d = last_b
                else:
                    y = d.year + (d.month == 12)
                    m = d.month % 12 + 1
                    ld = calendar.monthrange(y, m)[1]
                    d = datetime.date(y, m, ld)
                    while d.weekday() >= 5:
                        d -= one_day
            else:
                if d > last_b:
                    d = last_b
                else:
                    y = d.year - (d.month == 1)
                    m = 12 if d.month == 1 else d.month - 1
                    ld = calendar.monthrange(y, m)[1]
                    d = datetime.date(y, m, ld)
                    while d.weekday() >= 5:
                        d -= one_day
    return d


def expected(p):
    date_str = p.get("date", "2016-01-01")
    y, m, day = (int(x) for x in date_str.split("-"))
    base = datetime.date(y, m, day)
    n = p.get("n", 1)
    steps = -n if p.get("op") == "sub" else n
    rolled = _step_cbm(base, p["offset"], steps)
    midnight = datetime.datetime(rolled.year, rolled.month, rolled.day)
    since_epoch = midnight - datetime.datetime(1970, 1, 1)
    midnight_ns = (
        since_epoch.days * 86400 + since_epoch.seconds
    ) * 10 ** 9
    return midnight_ns + p["ns"]
