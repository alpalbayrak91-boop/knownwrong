"""DatetimeIndex year/quarter-start flags are wrong while freq='MS' is attached."""


def cases():
    return [
        ("year_start, MS, January through December", True,
         {"start": "2020-01-01", "freq": "MS", "periods": 12,
          "attr": "is_year_start"}),
        ("quarter_start, MS, January through December", True,
         {"start": "2020-01-01", "freq": "MS", "periods": 12,
          "attr": "is_quarter_start"}),
        ("year_start, MS, February through January", True,
         {"start": "2020-02-01", "freq": "MS", "periods": 12,
          "attr": "is_year_start"}),
        ("year_start, same MS dates with freq cleared", False,
         {"start": "2020-01-01", "freq": "MS", "periods": 12,
          "attr": "is_year_start", "clear_freq": True}),
        ("quarter_start, same MS dates with freq cleared", False,
         {"start": "2020-01-01", "freq": "MS", "periods": 12,
          "attr": "is_quarter_start", "clear_freq": True}),
        ("year_start, QS, 8 quarters", False,
         {"start": "2020-01-01", "freq": "QS", "periods": 8,
          "attr": "is_year_start"}),
    ]


def observed(p):
    import pandas as pd
    idx = pd.date_range(p["start"], freq=p["freq"], periods=p["periods"])
    if p.get("clear_freq", False):
        idx.freq = None
    return [bool(value) for value in getattr(idx, p["attr"])]


def expected(p):
    # Documentation: "Boolean indicator if the date is the first day of the year"
    # (and analogously the first day of a quarter). These are per-date facts, so
    # frequency metadata cannot change them. Every date here is the first of a month.
    start_month = int(p["start"][5:7])
    start_day = int(p["start"][8:10])
    step = 1 if p["freq"] == "MS" else 3  # QS advances one quarter
    boundary_months = ((1,) if p["attr"] == "is_year_start"
                       else (1, 4, 7, 10))
    out = []
    for k in range(p["periods"]):
        month = (start_month - 1 + step * k) % 12 + 1
        out.append(start_day == 1 and month in boundary_months)
    return out
