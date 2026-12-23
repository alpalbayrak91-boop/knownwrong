"""pandas #49159: multi-block .loc assignment corrupts selected datetime values."""
import datetime


def make(times, days=1, extra=True, rows="list", cols="list"):
    return {
        "times": times,
        "days": days,
        "extra": extra,
        "rows": rows,
        "cols": cols,
    }


def cases():
    original = [
        "2022-10-15 11:00:00",
        "2022-10-15 12:00:00",
        "2022-10-15 13:00:00",
    ]
    return [
        ("multi-block with list row and column keys", True, make(original)),
        ("same assignment with a two-day shift", True, make([
            "2021-01-30 08:00:00",
            "2021-01-31 09:00:00",
            "2021-02-01 10:00:00",
        ], days=2)),
        ("same assignment across leap day", True, make([
            "2020-02-28 23:00:00",
            "2020-02-29 06:30:00",
            "2020-03-01 07:45:00",
        ])),
        ("single block with the same list keys", False, make(original, extra=False)),
        ("scalar column key on a multi-block frame", False, make(original, cols="scalar")),
        ("row slice instead of row list", False, make(original, rows="slice")),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"a": pd.to_datetime(p["times"])})
    if p["extra"]:
        df["b"] = 12

    rows = [1, 2] if p["rows"] == "list" else slice(1, 2)
    cols = ["a"] if p["cols"] == "list" else "a"
    df.loc[rows, cols] = df["a"] + pd.Timedelta(days=p["days"])

    # Corrupted integer cells remain distinguishable from timestamp strings.
    return [str(value) for value in df["a"].tolist()]


def expected(p):
    # Timedelta addition shifts every timestamp by the given duration; the
    # assignment replaces only rows 1 and 2, leaving row 0 unchanged.
    delta = datetime.timedelta(days=p["days"])
    result = []
    for i, text in enumerate(p["times"]):
        stamp = datetime.datetime.fromisoformat(text)
        if i in (1, 2):
            stamp += delta
        result.append(stamp.isoformat(sep=" "))
    return result
