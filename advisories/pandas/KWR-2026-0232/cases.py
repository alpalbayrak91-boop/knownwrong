"""DataFrameGroupBy.transform misaligns reordered UDF results within unsorted groups."""


def cases():
    return [
        ("reversed groups, unsorted index", True,
         {"index": [3, 1, 2, 0], "key": [1, 1, 2, 2],
          "v": [10, 20, 30, 40], "mode": "reverse"}),
        ("reversed groups, three unsorted groups", True,
         {"index": [6, 0, 4, 2, 5, 1], "key": [1, 1, 2, 2, 3, 3],
          "v": [1, 2, 3, 4, 5, 6], "mode": "reverse"}),
        ("reversed groups, unsorted interleaved groups", True,
         {"index": [9, 4, 7, 1, 8, 3], "key": [1, 2, 1, 2, 1, 2],
          "v": [1, 2, 3, 4, 5, 6], "mode": "reverse"}),
        ("identity UDF does not reorder the returned index", False,
         {"index": [3, 1, 2, 0], "key": [1, 1, 2, 2],
          "v": [10, 20, 30, 40], "mode": "identity"}),
        ("identity UDF, three unsorted groups", False,
         {"index": [6, 0, 4, 2, 5, 1], "key": [1, 1, 2, 2, 3, 3],
          "v": [1, 2, 3, 4, 5, 6], "mode": "identity"}),
        ("identity UDF, unsorted interleaved groups", False,
         {"index": [9, 4, 7, 1, 8, 3], "key": [1, 2, 1, 2, 1, 2],
          "v": [1, 2, 3, 4, 5, 6], "mode": "identity"}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"key": p["key"], "v": p["v"]}, index=p["index"])

    def udf(x):
        if p["mode"] == "reverse":
            return x[::-1]
        return x

    out = df.groupby("key").transform(udf)
    return [int(v) for v in out["v"].tolist()]


def expected(p):
    # GH-45648: a UDF result with a different index must be aligned with the
    # input's index, by reindexing it onto the group's index. Reversing a group
    # changes its row order but preserves each index label's associated value.
    index, key, values = p["index"], p["key"], p["v"]
    out = [None] * len(index)
    for k in sorted(set(key)):
        positions = [i for i, kk in enumerate(key) if kk == k]
        labels = [index[i] for i in positions]
        vals = [values[i] for i in positions]
        if p["mode"] == "reverse":
            labels = labels[::-1]
            vals = vals[::-1]
        value_by_label = dict(zip(labels, vals))
        for i in positions:
            out[i] = value_by_label[index[i]]
    return out
