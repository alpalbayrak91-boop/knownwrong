"""pandas DataFrame.convert_dtypes() truncates columns of a sliced mixed-dtype frame."""


def cases():
    return [
        ("issue repro: 2 rows, int+str columns", True,
         {"data": [[1, "a"], [2, "b"], ["c", 3]],
          "columns": ["col1", "col2"], "rows": [0, 1]}),
        ("3 rows kept, int+str columns", True,
         {"data": [[1, "a"], [2, "b"], [3, "c"], ["d", 4]],
          "columns": ["col1", "col2"], "rows": [0, 1, 2]}),
        ("2 rows kept, different int+str values", True,
         {"data": [[10, "x"], [20, "y"], ["z", 30]],
          "columns": ["col1", "col2"], "rows": [0, 1]}),
        ("no slice: full frame with homogeneous columns", False,
         {"data": [[1, "a"], [2, "b"], [3, "c"]],
          "columns": ["col1", "col2"], "rows": [0, 1, 2]}),
        ("slice of a single-dtype frame", False,
         {"data": [[1, 2], [3, 4], [5, 6]],
          "columns": ["col1", "col2"], "rows": [0, 1]}),
        ("slice of a frame with one object column", False,
         {"data": [[1, "a"], [2, "b"], [3, "c"]],
          "columns": ["col1", "col2"], "rows": [0, 1]}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame(data=p["data"], columns=p["columns"])
    df = df.loc[p["rows"]].copy()
    out = df.convert_dtypes()
    # Per-column lengths expose truncation even though out.shape still looks correct.
    return {
        "shape": list(out.shape),
        "lengths": [int(out[c].shape[0]) for c in out.columns],
        "col2": [str(v) for v in out["col2"].tolist()],
    }


def expected(p):
    # convert_dtypes() is documented to "Convert columns to the best possible dtypes";
    # changing dtypes cannot drop rows or change values. With the default RangeIndex,
    # the selected labels in rows are also positional indices into data.
    rows = p["rows"]
    return {
        "shape": [len(rows), len(p["columns"])],
        "lengths": [len(rows)] * len(p["columns"]),
        "col2": [str(p["data"][i][1]) for i in rows],
    }
