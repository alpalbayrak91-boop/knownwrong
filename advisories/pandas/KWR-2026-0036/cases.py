"""DataFrame.stack(future_stack=True) shifts single-level row labels first seen after NA."""


def cases():
    return [
        ("object index, pd.NA before label", True,
         {"index": [None, "a"], "dtype": "object", "cols": ["c1"], "values": [[1], [2]], "future_stack": True}),
        ("float64 index, NaN before labels", True,
         {"index": [None, 1.0, 2.0], "dtype": "float64", "cols": ["c1", "c2"], "values": [[1, 2], [3, 4], [5, 6]], "future_stack": True}),
        ("Int64 index, NA between labels", True,
         {"index": [10, None, 20], "dtype": "Int64", "cols": ["c1"], "values": [[1], [2], [3]], "future_stack": True}),
        ("missing label only at the end", False,
         {"index": ["a", "b", None], "dtype": "object", "cols": ["c1"], "values": [[1], [2], [3]], "future_stack": True}),
        ("label after NA already seen before NA", False,
         {"index": ["a", "b", None, "a"], "dtype": "object", "cols": ["c1"], "values": [[1], [2], [3], [4]], "future_stack": True}),
        ("same trigger with future_stack=False", False,
         {"index": [None, "a"], "dtype": "object", "cols": ["c1"], "values": [[1], [2]], "future_stack": False}),
    ]


def _build_df(p):
    import numpy as np
    import pandas as pd

    dtype = p.get("dtype", "object")
    raw = p["index"]
    if dtype == "object":
        idx = pd.Index([pd.NA if v is None else v for v in raw], dtype=object)
    elif dtype == "float64":
        idx = pd.Index([np.nan if v is None else float(v) for v in raw], dtype="float64")
    elif dtype == "Int64":
        idx = pd.Index([pd.NA if v is None else int(v) for v in raw], dtype="Int64")
    elif dtype == "string":
        idx = pd.Index([pd.NA if v is None else str(v) for v in raw], dtype="string")
    elif dtype == "category":
        idx = pd.CategoricalIndex([np.nan if v is None else str(v) for v in raw])
    elif dtype == "datetime64":
        idx = pd.DatetimeIndex([pd.NaT if v is None else f"2023-01-0{int(v) + 1}" for v in raw])
    else:
        idx = pd.Index(raw)
    if p.get("multi_index", False):
        idx = pd.MultiIndex.from_arrays([idx, list(range(len(raw)))])
    return pd.DataFrame(p["values"], index=idx, columns=p["cols"])


def observed(p):
    import pandas as pd

    df = _build_df(p)
    if p.get("future_stack", True):
        s = df.stack(future_stack=True)
    else:
        s = df.stack(future_stack=False, dropna=False)
    labels = []
    for v in s.index.get_level_values(0):
        if pd.isna(v):
            labels.append("missing")
        else:
            labels.append(str(v))
    return {"labels": labels, "values": [int(x) for x in s.tolist()]}


def expected(p):
    dtype = p.get("dtype", "object")
    labels = []
    values = []
    for i, row_label in enumerate(p["index"]):
        if row_label is None:
            lab = "missing"
        elif dtype == "float64":
            lab = str(float(row_label))
        elif dtype == "datetime64":
            lab = f"2023-01-0{int(row_label) + 1} 00:00:00"
        else:
            lab = str(row_label)
        for j, _col in enumerate(p["cols"]):
            labels.append(lab)
            values.append(int(p["values"][i][j]))
    return {"labels": labels, "values": values}
