"""A no-op descending column sort takes a broken ignore_index early-return path."""


def cases():
    return [
        ("integer row index, columns already descending", True,
         {"index": [10, 20, 30], "multi": False,
          "columns": ["y", "x"], "data": [[1, 2], [3, 4], [5, 6]],
          "ignore_index": True, "ascending": False}),
        ("string row index, columns already descending", True,
         {"index": ["r1", "r2", "r3"], "multi": False,
          "columns": ["c", "b", "a"],
          "data": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
          "ignore_index": True, "ascending": False}),
        ("MultiIndex rows, columns already descending", True,
         {"index": [["g1", "g1", "g2"], [1, 2, 1]], "multi": True,
          "columns": ["e", "d"], "data": [[1, 3], [2, 1], [8, 4]],
          "ignore_index": True, "ascending": False}),
        ("changing to ascending requires a real sort", False,
         {"index": [10, 20, 30], "multi": False,
          "columns": ["y", "x"], "data": [[1, 2], [3, 4], [5, 6]],
          "ignore_index": True, "ascending": True}),
        ("disabling ignore_index avoids the broken path", False,
         {"index": [10, 20, 30], "multi": False,
          "columns": ["y", "x"], "data": [[1, 2], [3, 4], [5, 6]],
          "ignore_index": False, "ascending": False}),
        ("descending sort that must reorder columns", False,
         {"index": [10, 20, 30], "multi": False,
          "columns": ["x", "y"], "data": [[1, 2], [3, 4], [5, 6]],
          "ignore_index": True, "ascending": False}),
    ]


def observed(p):
    import pandas as pd

    if p["multi"]:
        index = pd.MultiIndex.from_arrays(p["index"])
    else:
        index = p["index"]
    df = pd.DataFrame(p["data"], index=index, columns=p["columns"])
    out = df.sort_index(
        axis=1,
        ignore_index=p["ignore_index"],
        ascending=p["ascending"],
    )
    return {
        "index": out.index.tolist(),
        "columns": out.columns.tolist(),
        "data": out.to_numpy().tolist(),
    }


def expected(p):
    # The sort_index documentation says of ignore_index: "If True, the
    # resulting axis will be labeled 0, 1, ..., n - 1." Here the resulting
    # axis is the columns; sorting columns must never alter the row index,
    # including when the requested column order already holds.
    cols = p["columns"]
    order = sorted(
        range(len(cols)),
        key=lambda i: cols[i],
        reverse=not p["ascending"],
    )
    data = [[row[i] for i in order] for row in p["data"]]
    if p["ignore_index"]:
        out_columns = list(range(len(cols)))
    else:
        out_columns = [cols[i] for i in order]
    if p["multi"]:
        index = list(zip(*p["index"]))
    else:
        index = list(p["index"])
    return {"index": index, "columns": out_columns, "data": data}


def same(a, b):
    return a == b
