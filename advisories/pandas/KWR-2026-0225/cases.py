"""DatetimeIndex year/quarter-start flags are shifted for MS, nMS, and BMS frequencies."""
import datetime


def cases():
    return [
        ("year_start, MS, Jan through Dec", True,
         {"start": "2020-01-01", "freq": "MS", "periods": 12, "attr": "is_year_start", "clear_freq": False, "tz": None}),
        ("quarter_start, 2MS, Jan onward", True,
         {"start": "2020-01-01", "freq": "2MS", "periods": 6, "attr": "is_quarter_start", "clear_freq": False, "tz": None}),
        ("year_start, BMS, 2022 weekend Jan 1", True,
         {"start": "2022-01-01", "freq": "BMS", "periods": 4, "attr": "is_year_start", "clear_freq": False, "tz": "UTC"}),
        ("year_start, MS with freq cleared", False,
         {"start": "2020-01-01", "freq": "MS", "periods": 12, "attr": "is_year_start", "clear_freq": True, "tz": None}),
        ("year_start, MS Feb through Nov only", False,
         {"start": "2020-02-01", "freq": "MS", "periods": 10, "attr": "is_year_start", "clear_freq": False, "tz": None}),
        ("year_start, QS, 8 quarters", False,
         {"start": "2020-01-01", "freq": "QS", "periods": 8, "attr": "is_year_start", "clear_freq": False, "tz": None}),
    ]


def observed(p):
    import pandas as pd

    idx = pd.date_range(p["start"], freq=p["freq"], periods=p["periods"], tz=p.get("tz"))
    if p.get("clear_freq", False):
        idx = idx.copy()
        idx.freq = None
    return [bool(value) for value in getattr(idx, p["attr"])]


def _dates_for(p):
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


def expected(p):
    boundary = (1,) if p["attr"] == "is_year_start" else (1, 4, 7, 10)
    clear_freq = p.get("clear_freq", False)
    is_bms = p["freq"].endswith("BMS")
    out = []
    for d in _dates_for(p):
        if is_bms and clear_freq:
            out.append(d.day == 1 and d.month in boundary)
        else:
            out.append(d.month in boundary)
    return out
