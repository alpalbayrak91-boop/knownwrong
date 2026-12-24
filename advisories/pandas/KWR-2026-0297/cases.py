"""DatetimeIndex.intersection invents dates for out-of-phase multi-step non-Tick freqs."""
import datetime


def cases():
    return [
        ("quarterly 2Q, out-of-phase overlapping", True,
         {"freq": "quarter", "n_left": 2, "n_right": 2, "start_left": 0, "start_right": 1,
          "len_left": 3, "len_right": 3, "tz": None, "sort": None}),
        ("monthly 2ME, independent out-of-phase", True,
         {"freq": "month_end", "n_left": 2, "n_right": 2, "start_left": 0, "start_right": 1,
          "len_left": 4, "len_right": 4, "tz": None, "sort": False}),
        ("business day 2B, out-of-phase with tz", True,
         {"freq": "bday", "n_left": 2, "n_right": 2, "start_left": 0, "start_right": 1,
          "len_left": 4, "len_right": 4, "tz": "UTC", "sort": None}),
        ("monthly 2ME, same phase", False,
         {"freq": "month_end", "n_left": 2, "n_right": 2, "start_left": 0, "start_right": 2,
          "len_left": 4, "len_right": 4, "tz": None, "sort": None}),
        ("daily Tick 2D, out-of-phase", False,
         {"freq": "day", "n_left": 2, "n_right": 2, "start_left": 0, "start_right": 1,
          "len_left": 4, "len_right": 4, "tz": None, "sort": None}),
        ("monthly 2ME, disjoint spans", False,
         {"freq": "month_end", "n_left": 2, "n_right": 2, "start_left": 0, "start_right": 7,
          "len_left": 3, "len_right": 3, "tz": None, "sort": None}),
    ]


def _grid_dates(freq_kind, count=24):
    if freq_kind == "day":
        base = datetime.date(2020, 1, 1)
        return [(base + datetime.timedelta(days=i)).isoformat() for i in range(count)]
    if freq_kind == "bday":
        d = datetime.date(2020, 1, 1)
        out = []
        while len(out) < count:
            if d.weekday() < 5:
                out.append(d.isoformat())
            d += datetime.timedelta(days=1)
        return out
    if freq_kind == "week":
        base = datetime.date(2020, 1, 5)  # Sunday
        return [(base + datetime.timedelta(days=7 * i)).isoformat() for i in range(count)]
    if freq_kind == "month_begin":
        y, m = 2020, 1
        out = []
        for _ in range(count):
            out.append(datetime.date(y, m, 1).isoformat())
            m += 1
            if m > 12:
                y, m = y + 1, 1
        return out
    if freq_kind == "month_end":
        y, m = 2020, 1
        out = []
        for _ in range(count):
            ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
            out.append((datetime.date(ny, nm, 1) - datetime.timedelta(days=1)).isoformat())
            y, m = ny, nm
        return out
    if freq_kind == "quarter":
        y, m = 2018, 12
        out = []
        for _ in range(count):
            ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
            out.append((datetime.date(ny, nm, 1) - datetime.timedelta(days=1)).isoformat())
            m += 3
            if m > 12:
                y += 1
                m -= 12
        return out
    # year
    return [datetime.date(2010 + i, 12, 31).isoformat() for i in range(count)]


def _offset(freq_kind, n):
    import pandas as pd

    if freq_kind is None:
        return None
    return {
        "day": pd.offsets.Day(n),
        "bday": pd.offsets.BDay(n),
        "week": pd.offsets.Week(n, weekday=6),
        "month_begin": pd.offsets.MonthBegin(n),
        "month_end": pd.offsets.MonthEnd(n),
        "quarter": pd.offsets.QuarterEnd(n, startingMonth=12),
        "year": pd.offsets.YearEnd(n, month=12),
    }[freq_kind]


def observed(p):
    import pandas as pd

    grid = _grid_dates(p["freq"])
    left_dates = grid[p["start_left"] : p["start_left"] + p["len_left"] * p["n_left"] : p["n_left"]]
    right_dates = grid[p["start_right"] : p["start_right"] + p["len_right"] * p["n_right"] : p["n_right"]]
    left_freq = None if p.get("drop_freq") else _offset(p["freq"], p["n_left"])
    right_freq = None if p.get("drop_freq") else _offset(p["freq"], p["n_right"])
    left = pd.DatetimeIndex(left_dates, freq=left_freq, tz=p.get("tz"))
    right = pd.DatetimeIndex(right_dates, freq=right_freq, tz=p.get("tz"))
    res = left.intersection(right, sort=p.get("sort"))
    return [d.strftime("%Y-%m-%d") for d in res]


def expected(p):
    grid = _grid_dates(p["freq"])
    left = grid[p["start_left"] : p["start_left"] + p["len_left"] * p["n_left"] : p["n_left"]]
    right = set(grid[p["start_right"] : p["start_right"] + p["len_right"] * p["n_right"] : p["n_right"]])
    common = [d for d in left if d in right]
    if p.get("sort") is False:
        return common
    return sorted(common)
