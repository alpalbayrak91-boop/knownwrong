"""A no-op descending column sort must not replace the row labels."""


def cases():
    return [
        ("integer row index, no-op descending column sort", True,
         {"index": [10, 20, 30], "multi": False,
          "columns": ["y", "x"], "data": [[1, 2], [3, 4], [5, 6]],
          "ignore_index": True, "ascending": False}),
        ("string row index, no-op descending column sort", True,
         {"index": ["r1", "r2", "r3"], "multi": False,
          "columns": ["c", "b", "a"],
          "data": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
          "ignore_index": True, "ascending": False}),
        ("MultiIndex rows, no-op descending column sort", True,
         {"index": [["g1", "g1", "g2"], [1, 2, 1]], "multi": True,
          "columns": ["e", "d"], "data": [[1, 3], [2, 1], [8, 4]],
          "ignore_index": True, "ascending": False}),
        ("integer row index, ignore_index disabled", False,
         {"index": [10, 20, 30], "multi": False,
          "columns": ["y", "x"], "data": [[1, 2], [3, 4], [5, 6]],
          "ignore_index": False, "ascending": False}),
        ("string row index, ignore_index disabled", False,
         {"index": ["r1", "r2", "r3"], "multi": False,
          "columns": ["c", "b", "a"],
          "data": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
          "ignore_index": False, "ascending": False}),
        ("MultiIndex rows, ignore_index disabled", False,
         {"index": [["g1", "g1", "g2"], [1, 2, 1]], "multi": True,
          "columns": ["e", "d"], "data": [[1, 3], [2, 1], [8, 4]],
          "ignore_index": False, "ascending": False}),
    ]


def observed(p):
    import pandas as pd

    if p["multi"]:
        index = pd.MultiIndex.from_arrays(p["index"])
    else:
        index = p["index"]
    df = pd.DataFrame(p["data"], index=index, columns=p["columns"])
    kwargs = {"axis": 1, "ascending": p["ascending"]}
    if p["ignore_index"]:
        kwargs["ignore_index"] = True
    out = df.sort_index(**kwargs)
    # Only the row axis is evidence here; older releases have separate
    # ignore_index column-relabelling defects on other sort_index paths.
    return out.index.tolist()


def expected(p):
    # The sort_index documentation says of ignore_index: "If True, the
    # resulting axis will be labeled 0, 1, ..., n - 1." With axis=1 the
    # resulting axis is the columns, so sorting or relabelling cannot change
    # the row index, even when the requested column order already holds.
    if p["multi"]:
        return list(zip(*p["index"]))
    return list(p["index"])
