"""numpy.busday_count used the wrong half-open interval for reversed dates
under any weekmask, holidays, or busdaycal (PR #23229)."""
from datetime import date, timedelta


def cases():
    return [
        ("reversed, Saturday to Thursday, default weekmask", True,
         {"begin": "2000-01-01", "end": "1999-12-30", "weekmask": "1111100", "holidays": []}),
        ("reversed, Monday to Sunday, default weekmask", True,
         {"begin": "2023-02-06", "end": "2023-02-05", "weekmask": "1111100", "holidays": []}),
        ("reversed, Sun-Thu weekmask, Friday to Thursday", True,
         {"begin": "2023-02-10", "end": "2023-02-09", "weekmask": "1111001", "holidays": []}),
        ("reversed, holiday at enddates", True,
         {"begin": "2023-02-08", "end": "2023-02-07", "weekmask": "1111100", "holidays": ["2023-02-07"]}),
        ("reversed, two business-day endpoints", False,
         {"begin": "2023-02-09", "end": "2023-02-07", "weekmask": "1111100", "holidays": []}),
        ("reversed, two weekend endpoints", False,
         {"begin": "2023-02-12", "end": "2023-02-04", "weekmask": "1111100", "holidays": []}),
        ("forward, Thursday to Saturday", False,
         {"begin": "1999-12-30", "end": "2000-01-01", "weekmask": "1111100", "holidays": []}),
        ("equal dates", False,
         {"begin": "2023-02-06", "end": "2023-02-06", "weekmask": "1111100", "holidays": []}),
    ]


def _is_valid_day(d, weekmask, holiday_set):
    return weekmask[d.weekday()] == "1" and d not in holiday_set


def expected(p):
    begin = date.fromisoformat(p["begin"])
    end = date.fromisoformat(p["end"])
    one_day = timedelta(days=1)
    weekmask = p["weekmask"]
    holiday_set = {date.fromisoformat(h) for h in p["holidays"]}

    if begin <= end:
        first, stop, sign = begin, end, 1
    else:
        first, stop, sign = end + one_day, begin + one_day, -1

    count = 0
    day = first
    while day < stop:
        if _is_valid_day(day, weekmask, holiday_set):
            count += 1
        day += one_day
    return sign * count


def observed(p):
    import numpy as np

    return int(np.busday_count(p["begin"], p["end"], weekmask=p["weekmask"], holidays=p["holidays"]))
