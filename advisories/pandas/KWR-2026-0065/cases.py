"""pandas DataFrame.min(axis=1, skipna=False) ignores a leading NaT in UTC datetime rows."""
import datetime


def cases():
    return [
        ("UTC, skipna=False, row with leading NaT", True,
         {"rows": [["NaT", "1900-01-02"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
        ("UTC, skipna=False, leading NaT, three columns", True,
         {"rows": [["NaT", "1900-01-02", "1900-01-05"], ["1900-01-01", "1900-01-03", "1900-01-04"]],
          "tz": "UTC", "skipna": False}),
        ("UTC, skipna=False, leading NaT, later row", True,
         {"rows": [["1900-01-01", "1900-01-03"], ["NaT", "1900-01-02"]], "tz": "UTC", "skipna": False}),
        ("UTC, skipna=False, NaT in second column", False,
         {"rows": [["1900-01-02", "NaT"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
        ("naive datetimes, skipna=False, leading NaT", False,
         {"rows": [["NaT", "1900-01-02"], ["1900-01-01", "1900-01-03"]], "tz": None, "skipna": False}),
        ("UTC, axis=0 column-wise, skipna=False", False,
         {"rows": [["NaT", "1900-01-02"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False, "axis": 0}),
        ("UTC, skipna=False, no NaT at all", False,
         {"rows": [["1900-01-02", "1900-01-05"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
    ]


def _parse(s):
    if s == "NaT":
        return None
    return datetime.datetime.strptime(s, "%Y-%m-%d")


def observed(p):
    import pandas as pd
    rows = [[_parse(v) for v in r] for r in p["rows"]]
    df = pd.DataFrame(rows, columns=["c%d" % (i + 1) for i in range(len(rows[0]))])
    if p["tz"] is not None:
        df = df.apply(lambda s: s.dt.tz_localize(p["tz"]))
    axis = p.get("axis", 1)
    res = df.min(axis=axis, skipna=p["skipna"])
    # NaT / NaN both become the string "NaT"; timestamps become ISO strings.
    return [("NaT" if pd.isna(v) else v.isoformat()) for v in res]


def expected(p):
    # Row-wise minimum: with skipna=False a row containing any NaT is NaT;
    # with skipna=True NaT entries are ignored and the smallest remaining value wins.
    # All values share one timezone, so comparing the naive wall-clock times is exact.
    rows = [[_parse(v) for v in r] for r in p["rows"]]
    axis = p.get("axis", 1)
    if axis == 0:
        cols = list(zip(*rows))
    else:
        cols = rows
    out = []
    for col in cols:
        vals = [v for v in col if v is not None]
        if not p["skipna"] and len(vals) != len(col):
            out.append("NaT")
        elif not vals:
            out.append("NaT")
        else:
            m = min(vals)
            out.append(m.isoformat() + ("+00:00" if p["tz"] == "UTC" else ""))
    return out
