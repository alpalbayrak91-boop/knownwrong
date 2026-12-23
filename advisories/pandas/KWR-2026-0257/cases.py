"""Non-nano DatetimeIndex addition loses sub-unit CustomBusinessMonth offset precision."""
import calendar
import datetime


def cases():
    return [
        ("MonthBegin, second index, 1 ns offset", True,
         {"offset": "CustomBusinessMonthBegin", "unit": "s", "ns": 1}),
        ("MonthEnd, second index, 1 ns offset", True,
         {"offset": "CustomBusinessMonthEnd", "unit": "s", "ns": 1}),
        ("MonthEnd, millisecond index, 1 ns offset", True,
         {"offset": "CustomBusinessMonthEnd", "unit": "ms", "ns": 1}),
        ("MonthBegin, nanosecond index keeps 1 ns", False,
         {"offset": "CustomBusinessMonthBegin", "unit": "ns", "ns": 1}),
        ("MonthEnd, whole-second offset on second index", False,
         {"offset": "CustomBusinessMonthEnd", "unit": "s", "ns": 10 ** 9}),
        ("MonthBegin, whole-millisecond offset on millisecond index", False,
         {"offset": "CustomBusinessMonthBegin", "unit": "ms", "ns": 10 ** 6}),
    ]


def observed(p):
    import pandas as pd

    # Build the index with the requested resolution without relying on the
    # `unit=` keyword of date_range, which older releases do not accept.
    dti = pd.DatetimeIndex(["2016-01-01"]).as_unit(p["unit"])
    offset = getattr(pd.offsets, p["offset"])(
        offset=pd.Timedelta(p["ns"], unit="ns")
    )
    result = dti + offset
    return int(result[0].value)


def expected(p):
    # The documented offset parameter is a "Time offset to apply", so its full
    # value must be added rather than rounded to the input index's resolution.
    # The index starts on Friday 2016-01-01 and n defaults to 1. MonthBegin
    # therefore selects February's first weekday; MonthEnd selects January's
    # last weekday. Compute those dates rather than relying on pandas.
    base = datetime.date(2016, 1, 1)
    one_day = datetime.timedelta(days=1)
    if p["offset"] == "CustomBusinessMonthBegin":
        year = base.year + (base.month == 12)
        month = base.month % 12 + 1
        rolled = datetime.date(year, month, 1)
        while rolled.weekday() >= 5:
            rolled += one_day
    else:
        last_day = calendar.monthrange(base.year, base.month)[1]
        rolled = datetime.date(base.year, base.month, last_day)
        while rolled.weekday() >= 5:
            rolled -= one_day

    midnight = datetime.datetime(rolled.year, rolled.month, rolled.day)
    since_epoch = midnight - datetime.datetime(1970, 1, 1)
    midnight_ns = (
        since_epoch.days * 86400 + since_epoch.seconds
    ) * 10 ** 9
    return midnight_ns + p["ns"]
