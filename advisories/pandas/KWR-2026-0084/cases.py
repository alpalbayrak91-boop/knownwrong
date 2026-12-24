"""pandas DataFrame.convert_dtypes() truncates string columns in multi-column object blocks (GH#64702)."""


def cases():
    return [
        ("issue repro: sliced 2 rows, int+str columns", True,
         {"data": [[1, "a"], [2, "b"], ["c", 3]],
          "columns": ["col1", "col2"], "rows": [0, 1]}),
        ("no slice: explicit dtype=object, int+str columns", True,
         {"data": [[1, "a"], [2, "b"]],
          "columns": ["col1", "col2"], "rows": [0, 1], "explicit_object": True}),
        ("3 rows kept, int+str columns, convert_string=False", True,
         {"data": [[1, "a"], [2, "b"], [3, "c"], ["d", 4]],
          "columns": ["col1", "col2"], "rows": [0, 1, 2],
          "kwargs": {"convert_string": False}}),
        ("bool+str columns, explicit dtype=object", True,
         {"data": [[True, "x"], [False, "y"]],
          "columns": ["col1", "col2"], "rows": [0, 1], "explicit_object": True}),
        ("no slice: default dtypes with homogeneous columns", False,
         {"data": [[1, "a"], [2, "b"], [3, "c"]],
          "columns": ["col1", "col2"], "rows": [0, 1, 2]}),
        ("infer_objects=False on sliced mixed-dtype frame", False,
         {"data": [[1, "a"], [2, "b"], ["c", 3]],
          "columns": ["col1", "col2"], "rows": [0, 1],
          "kwargs": {"infer_objects": False}}),
        ("single row kept after slice", False,
         {"data": [[1, "a"], [2, "b"], ["c", 3]],
          "columns": ["col1", "col2"], "rows": [0]}),
        ("slice of a frame with only one object column", False,
         {"data": [[1, "a"], [2, "b"], [3, "c"]],
          "columns": ["col1", "col2"], "rows": [0, 1]}),
    ]


def observed(p):
    import pandas as pd

    kw = dict(p.get("kwargs", {}))
    if p.get("explicit_object"):
        df = pd.DataFrame(data=p["data"], columns=p["columns"], dtype=object)
        if p["rows"] != list(range(len(p["data"]))):
            df = df.loc[p["rows"]].copy()
    else:
        df = pd.DataFrame(data=p["data"], columns=p["columns"])
        if p["rows"] != list(range(len(p["data"]))):
            df = df.loc[p["rows"]].copy()
    out = df.convert_dtypes(**kw)
    return {
        "shape": list(out.shape),
        "lengths": [int(out[c].shape[0]) for c in out.columns],
        "values": [
            [None if pd.isna(v) else (float(v) if isinstance(v, (bool, int, float)) else str(v))
             for v in out[c].tolist()]
            for c in out.columns
        ],
    }


def expected(p):
    rows = p["rows"]
    data = p["data"]
    ncols = len(p["columns"])
    return {
        "shape": [len(rows), ncols],
        "lengths": [len(rows)] * ncols,
        "values": [
            [None if data[i][c] is None else (float(data[i][c]) if isinstance(data[i][c], (bool, int, float)) else str(data[i][c]))
             for i in rows]
            for c in range(ncols)
        ],
    }
