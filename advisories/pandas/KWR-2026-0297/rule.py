import random


def sample(rng: random.Random):
    freq = rng.choice(["month_end", "month_begin", "quarter", "year", "bday", "week", "day"])
    n_left = rng.choice([1, 2, 2, 2, 3, 4])
    n_right = n_left if rng.random() < 0.85 else rng.choice([1, 2, 3, 4])
    drop_freq = rng.random() < 0.1
    len_left = rng.choice([0, 1, 2, 3, 4, 5, 5])
    len_right = rng.choice([0, 1, 2, 3, 4, 5, 5])
    max_start_l = max(0, 24 - len_left * n_left)
    max_start_r = max(0, 24 - len_right * n_right)
    start_left = rng.randint(0, max_start_l)
    start_right = rng.randint(0, max_start_r)
    tz = rng.choice([None, "UTC", "US/Eastern", "Europe/Berlin"])
    sort = rng.choice([None, False])
    return {
        "freq": freq,
        "n_left": n_left,
        "n_right": n_right,
        "drop_freq": drop_freq,
        "start_left": start_left,
        "start_right": start_right,
        "len_left": len_left,
        "len_right": len_right,
        "tz": tz,
        "sort": sort,
    }


def applies(p):
    if p.get("drop_freq"):
        return False
    if p["freq"] == "day":
        return False
    if p["len_left"] < 2 or p["len_right"] < 2:
        return False
    if p["n_left"] != p["n_right"] or p["n_left"] < 2:
        return False
    n = p["n_left"]
    if (p["start_left"] % n) == (p["start_right"] % n):
        return False
    l0 = p["start_left"]
    l1 = l0 + (p["len_left"] - 1) * n
    r0 = p["start_right"]
    r1 = r0 + (p["len_right"] - 1) * n
    return max(l0, r0) <= min(l1, r1)


def workaround(p):
    import datetime
    import pandas as pd

    freq_kind = p["freq"]
    count = 30
    if freq_kind == "day":
        base = datetime.date(2020, 1, 1)
        grid = [(base + datetime.timedelta(days=i)).isoformat() for i in range(count)]
    elif freq_kind == "bday":
        d = datetime.date(2020, 1, 1)
        grid = []
        while len(grid) < count:
            if d.weekday() < 5:
                grid.append(d.isoformat())
            d += datetime.timedelta(days=1)
    elif freq_kind == "week":
        base = datetime.date(2020, 1, 5)
        grid = [(base + datetime.timedelta(days=7 * i)).isoformat() for i in range(count)]
    elif freq_kind == "month_begin":
        y, m, grid = 2020, 1, []
        for _ in range(count):
            grid.append(datetime.date(y, m, 1).isoformat())
            m += 1
            if m > 12:
                y, m = y + 1, 1
    elif freq_kind == "month_end":
        y, m, grid = 2020, 1, []
        for _ in range(count):
            ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
            grid.append((datetime.date(ny, nm, 1) - datetime.timedelta(days=1)).isoformat())
            y, m = ny, nm
    elif freq_kind == "quarter":
        y, m, grid = 2018, 12, []
        for _ in range(count):
            ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
            grid.append((datetime.date(ny, nm, 1) - datetime.timedelta(days=1)).isoformat())
            m += 3
            if m > 12:
                y += 1
                m -= 12
    else:
        grid = [datetime.date(2010 + i, 12, 31).isoformat() for i in range(count)]

    offsets = {
        "day": pd.offsets.Day,
        "bday": pd.offsets.BDay,
        "week": lambda n: pd.offsets.Week(n, weekday=6),
        "month_begin": pd.offsets.MonthBegin,
        "month_end": pd.offsets.MonthEnd,
        "quarter": lambda n: pd.offsets.QuarterEnd(n, startingMonth=12),
        "year": lambda n: pd.offsets.YearEnd(n, month=12),
    }
    left_dates = grid[p["start_left"] : p["start_left"] + p["len_left"] * p["n_left"] : p["n_left"]]
    right_dates = grid[p["start_right"] : p["start_right"] + p["len_right"] * p["n_right"] : p["n_right"]]
    left_freq = None if p.get("drop_freq") else offsets[freq_kind](p["n_left"])
    right_freq = None if p.get("drop_freq") else offsets[freq_kind](p["n_right"])
    left = pd.DatetimeIndex(left_dates, freq=left_freq, tz=p.get("tz")).copy()
    right = pd.DatetimeIndex(right_dates, freq=right_freq, tz=p.get("tz")).copy()
    left.freq = None
    right.freq = None
    res = left.intersection(right, sort=p.get("sort"))
    return [d.strftime("%Y-%m-%d") for d in res]
