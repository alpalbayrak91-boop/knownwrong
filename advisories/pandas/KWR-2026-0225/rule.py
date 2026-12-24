import datetime
import random


def sample(rng: random.Random):
    freq = rng.choice([
        "MS", "MS", "2MS", "3MS", "4MS", "6MS", "10MS", "12MS",
        "BMS", "2BMS", "3BMS", "4BMS", "6BMS", "12BMS",
        "QS", "YS",
    ])
    attr = rng.choice(["is_year_start", "is_quarter_start"])
    year = rng.choice([2020, 2021, 2022, 2023, 2024])
    start_month = rng.randint(1, 12)
    start = f"{year}-{start_month:02d}-01"
    periods = rng.choice([0, 1, 2, 3, 4, 6, 8, 12])
    clear_freq = rng.random() < 0.2
    tz = rng.choice([None, None, "UTC", "US/Eastern"])
    return {
        "start": start,
        "freq": freq,
        "periods": periods,
        "attr": attr,
        "clear_freq": clear_freq,
        "tz": tz,
    }


def _dates(p):
    y = int(p["start"][0:4])
    m = int(p["start"][5:7])
    freq = p["freq"]
    if freq == "YS":
        if m != 1:
            y, m = y + 1, 1
        step = 12
    elif freq == "QS":
        while m not in (1, 4, 7, 10):
            m += 1
            if m > 12:
                y, m = y + 1, 1
        step = 3
    elif freq.endswith("BMS"):
        step = int(freq[:-3]) if freq[:-3] else 1
    elif freq.endswith("MS"):
        step = int(freq[:-2]) if freq[:-2] else 1
    else:
        step = 1
    is_bms = freq.endswith("BMS")
    out = []
    for _ in range(p["periods"]):
        d = datetime.date(y, m, 1)
        if is_bms:
            while d.weekday() >= 5:
                d += datetime.timedelta(days=1)
        out.append(d)
        m += step
        while m > 12:
            y += 1
            m -= 12
    return out


def applies(p):
    if p.get("clear_freq") or p["periods"] == 0:
        return False
    freq = p["freq"]
    dates = _dates(p)
    boundary = {1} if p["attr"] == "is_year_start" else {1, 4, 7, 10}
    months = {d.month for d in dates}
    shift_months = {1, 12} if p["attr"] == "is_year_start" else {1, 3, 4, 6, 7, 9, 10, 12}
    if freq.endswith("BMS"):
        step = int(freq[:-3]) if freq[:-3] else 1
        if step == 1:
            return bool(months & shift_months)
        return any(d.month in boundary and d.day != 1 for d in dates)
    if freq.endswith("MS"):
        step = int(freq[:-2]) if freq[:-2] else 1
        if 1 <= step <= 9:
            return bool(months & shift_months)
        return False
    return False


def workaround(p):
    import pandas as pd

    idx = pd.date_range(p["start"], freq=p["freq"], periods=p["periods"], tz=p.get("tz"))
    if p.get("clear_freq", False):
        idx = idx.copy()
        idx.freq = None
        return [bool(value) for value in getattr(idx, p["attr"])]
    if p["attr"] == "is_year_start":
        return [bool(v) for v in (idx.month == 1)]
    return [bool(v) for v in idx.month.isin([1, 4, 7, 10])]
