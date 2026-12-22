"""pandas.DataFrame.stack(future_stack=True) shifts index labels following pd.NA."""


def cases():
    return [
        ("pd.NA followed by one real label", True,
         {"index": ["NA", "a"], "cols": ["c1"], "values": [[1], [2]]}),
        ("pd.NA followed by two real labels", True,
         {"index": ["NA", "a", "b"], "cols": ["c1"], "values": [[1], [2], [3]]}),
        ("pd.NA between two real labels", True,
         {"index": ["a", "NA", "b"], "cols": ["c1"], "values": [[1], [2], [3]]}),
        ("missing label replaced by a real label", False,
         {"index": ["x", "a"], "cols": ["c1"], "values": [[1], [2]]}),
        ("three real labels and no missing value", False,
         {"index": ["x", "a", "b"], "cols": ["c1"], "values": [[1], [2], [3]]}),
        ("same trigger with future_stack=False", False,
         {"index": ["NA", "a"], "cols": ["c1"], "values": [[1], [2]],
          "future_stack": False}),
    ]


def observed(p):
    import pandas as pd

    idx = [pd.NA if v == "NA" else v for v in p["index"]]
    df = pd.DataFrame(
        p["values"], index=pd.Index(idx, dtype=object), columns=p["cols"]
    )
    s = df.stack(future_stack=p.get("future_stack", True))

    # Normalize only the missing-value sentinel. This isolates the corruption of
    # real labels from the separate choice of pd.NA versus NaN for a missing label.
    labels = []
    for v in s.index.get_level_values(0):
        if v is pd.NA or (isinstance(v, float) and v != v):
            labels.append("missing")
        else:
            labels.append(str(v))
    return {"labels": labels, "values": [int(x) for x in s.tolist()]}


def expected(p):
    # The documented operation is to "Stack the prescribed level(s) from columns
    # to index"; this preserves row labels and emits values in row-major order.
    # Thus each original real label must remain attached to that row's values.
    labels = []
    values = []
    for i, row_label in enumerate(p["index"]):
        for j, _col in enumerate(p["cols"]):
            labels.append("missing" if row_label == "NA" else row_label)
            values.append(int(p["values"][i][j]))
    return {"labels": labels, "values": values}
