"""numpy.busday_count used the wrong half-open interval for reversed dates
under any weekmask, holidays, or busdaycal, for scalar and array inputs (PR #23229)."""
from datetime import date, timedelta


def cases():
    return [
        ("reversed, Saturday to Thursday, default weekmask", True,
         {"begin": "2000-01-01", "end": "1999-12-30", "weekmask": "1111100", "holidays": []}),
        ("reversed, Monday to Sunday, default weekmask", True,
         {"begin": "2023-02-06", "end": "2023-02-05", "weekmask": "1111100", "holidays": []}),
        ("reversed, Sun-Thu weekmask, Friday to Thursday", True,
         {"begin": "2023-02-10", "end": "2023-02-09", "weekmask": "1111001", "holidays": []}),
        ("reversed, holiday at enddates via busdaycalendar", True,
         {"begin": "2023-02-08", "end": "2023-02-07", "weekmask": "1111100", "holidays": ["2023-02-07"], "use_busdaycal": True}),
        ("1-D date array mixing reversed and forward pairs", True,
         {"begin": ["2023-02-06", "1999-12-30"], "end": ["2023-02-05", "2000-01-01"], "weekmask": "1111100", "holidays": []}),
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


def _count_one(b_str, e_str, weekmask, holiday_set):
    begin = date.fromisoformat(b_str)
    end = date.fromisoformat(e_str)
    one_day = timedelta(days=1)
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


def expected(p):
    weekmask = p["weekmask"]
    holiday_set = {date.fromisoformat(h) for h in p["holidays"]}
    if isinstance(p["begin"], list):
        return [_count_one(b, e, weekmask, holiday_set) for b, e in zip(p["begin"], p["end"])]
    return _count_one(p["begin"], p["end"], weekmask, holiday_set)


def observed(p):
    import numpy as np

    if p.get("use_busdaycal"):
        cal = np.busdaycalendar(weekmask=p["weekmask"], holidays=p["holidays"])
        res = np.busday_count(p["begin"], p["end"], busdaycal=cal)
    else:
        res = np.busday_count(p["begin"], p["end"], weekmask=p["weekmask"], holidays=p["holidays"])
    return res.tolist() if isinstance(p["begin"], list) else int(res)
