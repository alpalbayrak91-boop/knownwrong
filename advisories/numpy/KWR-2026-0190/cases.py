"""numpy.busday_count used the wrong half-open interval for reversed dates."""
from datetime import date, timedelta


def cases():
    return [
        # The issue's example: Thursday is a business day, Saturday is not.
        ("reversed, Saturday to Thursday", True,
         {"begin": "2000-01-01", "end": "1999-12-30"}),
        # The old implementation counts no days in [Sunday, Monday).
        ("reversed, Monday to Sunday", True,
         {"begin": "2023-02-06", "end": "2023-02-05"}),
        # A longer span where the old result is one too negative.
        ("reversed, Sunday to Monday", True,
         {"begin": "2023-02-12", "end": "2023-02-06"}),
        # Both endpoints are business days, so swapping happens to agree.
        ("reversed, two business-day endpoints", False,
         {"begin": "2023-02-09", "end": "2023-02-07"}),
        # Both endpoints are weekend days, with business days between them.
        ("reversed, two weekend endpoints", False,
         {"begin": "2023-02-12", "end": "2023-02-04"}),
        # Forward order was unaffected, even with differing endpoint statuses.
        ("forward, Thursday to Saturday", False,
         {"begin": "1999-12-30", "end": "2000-01-01"}),
    ]


def expected(p):
    # The docstring says: "Counts the number of valid days between begindates
    # and enddates, not including the day of enddates", and an earlier enddates
    # makes the count negative. Thus forward order counts begin <= day < end,
    # while reversed order counts end < day <= begin and negates the result.
    # With the default weekmask, valid days are Monday through Friday.
    begin = date.fromisoformat(p["begin"])
    end = date.fromisoformat(p["end"])
    one_day = timedelta(days=1)

    if begin <= end:
        first, stop, sign = begin, end, 1
    else:
        first, stop, sign = end + one_day, begin + one_day, -1

    count = 0
    day = first
    while day < stop:
        if day.weekday() < 5:
            count += 1
        day += one_day
    return sign * count


def observed(p):
    import numpy as np
    return int(np.busday_count(p["begin"], p["end"]))
