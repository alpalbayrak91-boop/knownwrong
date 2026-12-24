"""DataFrameGroupBy.transform misaligns reordered or subset UDF results within unsorted groups."""


def cases():
    return [
        ("reversed groups, unsorted index", True,
         {"target": "frame", "index": [3, 1, 2, 0], "key": [1, 1, 2, 2],
          "v": [10.0, 20.0, 30.0, 40.0], "mode": "reverse", "sort": True}),
        ("sort_index UDF, unsorted groups", True,
         {"target": "frame", "index": [6, 0, 4, 2, 5, 1], "key": [1, 1, 2, 2, 3, 3],
          "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "mode": "sort_index", "sort": True}),
        ("subset UDF iloc[:-1], unsorted interleaved groups", True,
         {"target": "frame", "index": [9, 4, 7, 1, 8, 3], "key": [1, 2, 1, 2, 1, 2],
          "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "mode": "drop_last", "sort": False}),
        ("identity UDF does not reorder the returned index", False,
         {"target": "frame", "index": [3, 1, 2, 0], "key": [1, 1, 2, 2],
          "v": [10.0, 20.0, 30.0, 40.0], "mode": "identity", "sort": True}),
        ("reversed groups, sorted index", False,
         {"target": "frame", "index": [0, 1, 2, 3], "key": [1, 1, 2, 2],
          "v": [10.0, 20.0, 30.0, 40.0], "mode": "reverse", "sort": True}),
        ("SeriesGroupBy reversed groups, unsorted index", False,
         {"target": "series", "index": [3, 1, 2, 0], "key": [1, 1, 2, 2],
          "v": [10.0, 20.0, 30.0, 40.0], "mode": "reverse", "sort": True}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"key": p["key"], "v": p["v"]}, index=p["index"])
    mode = p["mode"]

    def udf(x):
        if mode == "reverse":
            return x[::-1]
        if mode == "sort_index":
            return x.sort_index()
        if mode == "drop_last":
            return x.iloc[:-1] if len(x) > 1 else x
        return x

    gb = df.groupby("key", sort=p.get("sort", True))
    out = gb["v"].transform(udf) if p.get("target", "frame") == "series" else gb.transform(udf)
    vals = out.tolist() if p.get("target", "frame") == "series" else out["v"].tolist()
    return [None if pd.isna(v) else float(v) for v in vals]


def expected(p):
    index, key, values = p["index"], p["key"], p["v"]
    mode = p["mode"]
    out = [None] * len(index)
    for k in set(key):
        positions = [i for i, kk in enumerate(key) if kk == k]
        labels = [index[i] for i in positions]
        vals = [float(values[i]) for i in positions]
        if mode == "reverse":
            labels, vals = labels[::-1], vals[::-1]
        elif mode == "sort_index":
            pairs = sorted(zip(labels, vals), key=lambda t: t[0])
            labels, vals = [t[0] for t in pairs], [t[1] for t in pairs]
        elif mode == "drop_last" and len(labels) > 1:
            labels, vals = labels[:-1], vals[:-1]
        value_by_label = dict(zip(labels, vals))
        for i in positions:
            out[i] = value_by_label.get(index[i], None)
    return out
