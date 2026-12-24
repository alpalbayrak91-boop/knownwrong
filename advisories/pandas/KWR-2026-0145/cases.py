"""pandas.Series.unstack and DataFrame.unstack with sort=False misplace values and missing cells (GH#55516, GH#54987)."""


def cases():
    return [
        ("interleaved outer groups, missing cells, level=-1", True,
         {"rows": ["t", "r", "s", "z", "v", "r"],
          "cols": ["z", "a", "z", "a", "a", "z"],
          "vals": [1.0, 5.0, 2.0, 2.0, 4.0, 3.0],
          "level": -1, "sort": False, "container": "Series"}),
        ("interleaved outer groups, full 2x2 grid, level=-1", True,
         {"rows": ["b", "a", "b", "a"], "cols": ["y", "x", "x", "y"],
          "vals": [1.0, 2.0, 3.0, 4.0],
          "level": -1, "sort": False, "container": "Series"}),
        ("grouped input, unstack level=0, sort=False", True,
         {"rows": ["2020", "2020", "2021", "2021"],
          "cols": ["Urban", "Rural", "Urban", "Rural"],
          "vals": [21.0, 11.0, 22.0, 12.0],
          "level": 0, "sort": False, "container": "Series"}),
        ("DataFrame interleaved outer groups, level=-1", True,
         {"rows": ["b", "a", "b", "a"], "cols": ["y", "x", "x", "y"],
          "vals": [1.0, 2.0, 3.0, 4.0],
          "level": -1, "sort": False, "container": "DataFrame"}),
        ("contiguous sorted outer groups, unsorted col order with NaN", True,
         {"rows": ["a", "b", "b"], "cols": ["y", "x", "y"],
          "vals": [1.0, 2.0, 3.0],
          "level": -1, "sort": False, "container": "Series"}),
        ("contiguous sorted outer groups, sort=False", False,
         {"rows": ["a", "a", "b", "b"], "cols": ["x", "y", "x", "y"],
          "vals": [1.0, 2.0, 3.0, 4.0],
          "level": -1, "sort": False, "container": "Series"}),
        ("same interleaved input but sort=True", False,
         {"rows": ["t", "r", "s", "z", "v", "r"],
          "cols": ["z", "a", "z", "a", "a", "z"],
          "vals": [1.0, 5.0, 2.0, 2.0, 4.0, 3.0],
          "level": -1, "sort": True, "container": "Series"}),
        ("grouped input, level=0, sort=True", False,
         {"rows": ["2020", "2020", "2021", "2021"],
          "cols": ["Urban", "Rural", "Urban", "Rural"],
          "vals": [21.0, 11.0, 22.0, 12.0],
          "level": 0, "sort": True, "container": "DataFrame"}),
    ]


def observed(p):
    import pandas as pd

    mi = pd.MultiIndex.from_arrays([p["rows"], p["cols"]])
    if p.get("container", "Series") == "DataFrame":
        obj = pd.DataFrame({"val": p["vals"]}, index=mi)
        df = obj.unstack(level=p.get("level", -1), sort=p["sort"])
        cols = [str(c[1]) for c in df.columns]
    else:
        obj = pd.Series(p["vals"], index=mi)
        df = obj.unstack(level=p.get("level", -1), sort=p["sort"])
        cols = [str(c) for c in df.columns]
    return {
        "index": [str(i) for i in df.index],
        "columns": cols,
        "values": [
            [None if pd.isna(v) else float(v) for v in row]
            for row in df.to_numpy()
        ],
    }


def expected(p):
    lvl = p.get("level", -1)
    v = lvl if lvl >= 0 else 2 + lvl
    if v == 1:
        row_keys, col_keys = p["rows"], p["cols"]
    else:
        row_keys, col_keys = p["cols"], p["rows"]
    if p["sort"]:
        row_labels = sorted(set(row_keys))
        col_labels = sorted(set(col_keys))
    else:
        row_labels = list(dict.fromkeys(row_keys))
        col_labels = list(dict.fromkeys(col_keys))
    cell = {}
    for r, c, val in zip(row_keys, col_keys, p["vals"]):
        cell[(r, c)] = float(val)
    return {
        "index": [str(r) for r in row_labels],
        "columns": [str(c) for c in col_labels],
        "values": [
            [cell.get((r, c)) for c in col_labels]
            for r in row_labels
        ],
    }
