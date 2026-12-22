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
    import inspect
    import pandas as pd

    idx = pd.MultiIndex.from_tuples([tuple(t) for t in p["index"]])
    s = pd.Series(p["values"], index=idx)

    # Older releases predate the sort keyword and provide only the sorted,
    # correctly mapped layout. Feature detection keeps the call runnable there;
    # comparing labelled cells below makes label ordering irrelevant.
    kwargs = {}
    if "sort" in inspect.signature(s.unstack).parameters:
        kwargs["sort"] = p["sort"]
    df = s.unstack(p["level"], **kwargs)

    cells = [
        [str(row), str(col), int(df.at[row, col])]
        for row in df.index
        for col in df.columns
    ]
    return sorted(cells)


def expected(p):
    # Unstacking moves the selected index level to the columns: each value keeps
    # its full key, with the other level supplying its row and the selected level
    # its column. sort only orders labels ("Sort the level values in the resulting
    # columns"), so it cannot change this key-to-cell mapping.
    level = p["level"]
    if level < 0:
        level += 2
    other = 1 - level

    cells = []
    for key, value in zip(p["index"], p["values"]):
        cells.append([str(key[other]), str(key[level]), value])
    return sorted(cells)
