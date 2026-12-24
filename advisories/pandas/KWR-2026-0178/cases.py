"""DataFrame.sort_index(axis=1, ignore_index=True) must reset columns, not rows, even when already sorted."""


def cases():
    return [
        ("already ascending columns, custom row index", True,
         {"cols": ["a", "b", "c"], "idx": ["r1", "r2"], "axis": 1, "asc": True, "ignore": True}),
        ("already descending columns, custom row index", True,
         {"cols": ["c", "b", "a"], "idx": ["r1", "r2"], "axis": 1, "asc": False, "ignore": True}),
        ("already ascending columns, default RangeIndex rows", True,
         {"cols": ["a", "b", "c"], "idx": [0, 1], "axis": 1, "asc": True, "ignore": True}),
        ("axis='columns' already sorted", True,
         {"cols": ["a", "b"], "idx": ["r1", "r2"], "axis": "columns", "asc": True, "ignore": True}),
        ("unsorted columns, axis=1, ignore_index=True", False,
         {"cols": ["b", "a", "c"], "idx": ["r1", "r2"], "axis": 1, "asc": True, "ignore": True}),
        ("already sorted columns, ignore_index=False", False,
         {"cols": ["a", "b", "c"], "idx": ["r1", "r2"], "axis": 1, "asc": True, "ignore": False}),
        ("axis=0, already sorted rows, ignore_index=True", False,
         {"cols": ["a", "b", "c"], "idx": ["r1", "r2"], "axis": 0, "asc": True, "ignore": True}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame(
        [[r * 10 + c for c in range(len(p["cols"]))] for r in range(len(p["idx"]))],
        index=p["idx"],
        columns=p["cols"],
    )
    out = df.sort_index(axis=p["axis"], ascending=p["asc"], ignore_index=p["ignore"])
    return {"index": out.index.tolist(), "columns": out.columns.tolist()}


def expected(p):
    idx = list(p["idx"])
    cols = list(p["cols"])
    if p["axis"] in (1, "columns"):
        new_cols = list(range(len(cols))) if p["ignore"] else sorted(cols, reverse=not p["asc"])
        return {"index": idx, "columns": new_cols}
    new_idx = list(range(len(idx))) if p["ignore"] else sorted(idx, reverse=not p["asc"])
    return {"index": new_idx, "columns": cols}
