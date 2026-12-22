"""DataFrame.reindex broadcasts old values into new cells of unsigned-integer
frames instead of using fill_value when both axes are expanded together."""


def cases():
    return [
        ("uint8, new row and column labels", True,
         {"data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c", "d"], "new_columns": ["q", "w", "e", "r"],
          "fill": 10, "dtype": "uint8"}),
        ("uint16, new row and column labels", True,
         {"data": [[5, 6], [7, 8]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["q", "w", "e"],
          "fill": 20, "dtype": "uint16"}),
        ("uint8, different labels and fill value", True,
         {"data": [[2, 3], [4, 5]], "index": ["x", "y"], "columns": ["m", "n"],
          "new_index": ["x", "y", "z"], "new_columns": ["m", "n", "o"],
          "fill": 7, "dtype": "uint8"}),
        ("int64, same expansion is correct", False,
         {"data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c", "d"], "new_columns": ["q", "w", "e", "r"],
          "fill": 10, "dtype": "int64"}),
        ("uint8, index axis only", False,
         {"data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c", "d"], "new_columns": None,
          "fill": 10, "dtype": "uint8"}),
        ("uint8, columns axis only", False,
         {"data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": None, "new_columns": ["q", "w", "e", "r"],
          "fill": 10, "dtype": "uint8"}),
        ("uint8, both arguments but no new column", False,
         {"data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["q", "w"],
          "fill": 9, "dtype": "uint8"}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame(
        p["data"], index=p["index"], columns=p["columns"], dtype=p["dtype"]
    )
    kwargs = {"fill_value": p["fill"]}
    if p["new_index"] is not None:
        kwargs["index"] = p["new_index"]
    if p["new_columns"] is not None:
        kwargs["columns"] = p["new_columns"]
    out = df.reindex(**kwargs)
    return [[int(value) for value in row] for row in out.values.tolist()]


def expected(p):
    # The documented fill_value rule is "Value to use for missing values".
    # Existing labels retain their values; a cell involving a newly introduced
    # label is missing in the original frame and therefore gets fill_value.
    rows = p["new_index"] if p["new_index"] is not None else p["index"]
    cols = p["new_columns"] if p["new_columns"] is not None else p["columns"]
    old = {}
    for i, row in enumerate(p["index"]):
        for j, col in enumerate(p["columns"]):
            old[(row, col)] = p["data"][i][j]
    return [[old.get((row, col), p["fill"]) for col in cols] for row in rows]
