"""Grouped input is column-major, but buggy unstack(sort=False) refills row-major."""


def cases():
    return [
        ("level 0, sort=False, grouped years", True,
         {"index": [[2020, "Urban"], [2020, "Rural"],
                    [2021, "Urban"], [2021, "Rural"]],
          "values": [21, 11, 22, 12], "level": 0, "sort": False}),
        ("level 0, sort=False, two grouped columns", True,
         {"index": [["b", 1], ["b", 2], ["a", 1], ["a", 2]],
          "values": [10, 20, 30, 40], "level": 0, "sort": False}),
        ("level 0, sort=False, three rows per group", True,
         {"index": [["c", 1], ["c", 2], ["c", 3],
                    ["a", 1], ["a", 2], ["a", 3]],
          "values": [1, 2, 3, 4, 5, 6], "level": 0, "sort": False}),
        ("same grouped input but sort=True", False,
         {"index": [[2020, "Urban"], [2020, "Rural"],
                    [2021, "Urban"], [2021, "Rural"]],
          "values": [21, 11, 22, 12], "level": 0, "sort": True}),
        ("same grouped input but unstack the last level", False,
         {"index": [[2020, "Urban"], [2020, "Rural"],
                    [2021, "Urban"], [2021, "Rural"]],
          "values": [21, 11, 22, 12], "level": -1, "sort": False}),
        ("non-last level but input already interleaved in output order", False,
         {"index": [["b", 1], ["a", 1], ["b", 2], ["a", 2]],
          "values": [10, 30, 20, 40], "level": 0, "sort": False}),
    ]


def observed(p):
    import pandas as pd
    idx = pd.MultiIndex.from_tuples([tuple(t) for t in p["index"]])
    s = pd.Series(p["values"], index=idx)
    df = s.unstack(p["level"], sort=p["sort"])
    return {
        "rows": [str(r) for r in df.index.tolist()],
        "cols": [str(c) for c in df.columns.tolist()],
        "values": [[int(v) for v in row] for row in df.values.tolist()],
    }


def expected(p):
    # Each input entry must land at row = its key without `level`, and
    # column = its key at `level`. With sort=False, labels retain order of
    # first appearance; pandas documents sort as "Sort the level values in
    # the resulting columns". For these complete grids, sort=True gives
    # sorted row and column labels.
    level = p["level"]
    nlevels = len(p["index"][0])
    if level < 0:
        level += nlevels

    rows, cols, cells = [], [], {}
    for key, val in zip(p["index"], p["values"]):
        row = tuple(key[i] for i in range(nlevels) if i != level)
        col = key[level]
        if row not in rows:
            rows.append(row)
        if col not in cols:
            cols.append(col)
        cells[(row, col)] = val

    if p["sort"]:
        rows = sorted(rows)
        cols = sorted(cols)

    return {
        "rows": [str(r[0]) if len(r) == 1 else str(r) for r in rows],
        "cols": [str(c) for c in cols],
        "values": [[cells[(r, c)] for c in cols] for r in rows],
    }
