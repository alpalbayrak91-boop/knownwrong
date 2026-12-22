"""Datetime groupby.transform('nunique') returns timestamps instead of integer counts."""


def cases():
    return [
        ("two datetime groups", True,
         {"values": ["2020-01-01", "2020-01-01", "2020-01-02",
                     "2020-02-01", "2020-02-01", "2020-02-02"],
          "groups": ["a", "a", "a", "b", "b", "b"], "kind": "datetime"}),
        ("single datetime group", True,
         {"values": ["2020-01-01", "2020-01-01", "2020-01-03"],
          "groups": ["a", "a", "a"], "kind": "datetime"}),
        ("three datetime groups with different counts", True,
         {"values": ["2020-01-01", "2020-01-02", "2020-01-02",
                     "2020-03-01", "2020-03-01", "2020-03-01",
                     "2020-04-01", "2020-04-02", "2020-04-02"],
          "groups": ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
          "kind": "datetime"}),
        ("integer dtype is unaffected", False,
         {"values": [1, 1, 2, 3, 3, 4],
          "groups": ["a", "a", "a", "b", "b", "b"], "kind": "integer"}),
        ("string dtype is unaffected", False,
         {"values": ["x", "x", "y", "z", "z", "w"],
          "groups": ["a", "a", "a", "b", "b", "b"], "kind": "string"}),
        ("float dtype is unaffected", False,
         {"values": [1.5, 1.5, 2.5, 3.5, 3.5, 4.5],
          "groups": ["a", "a", "a", "b", "b", "b"], "kind": "float"}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"g": p["groups"], "v": p["values"]})
    if p["kind"] == "datetime":
        df["v"] = pd.to_datetime(df["v"])
    out = df.groupby("g")["v"].transform("nunique")

    # Preserve the bug: a datetime result is semantically different from an
    # integer count. Converting it to int64 would hide the defect by recovering
    # the count stored in the timestamp's nanosecond offset.
    if str(out.dtype).startswith("datetime64"):
        return [x.isoformat() for x in out]
    return [int(x) for x in out.tolist()]


def expected(p):
    # GroupBy.nunique is documented to "Return number of unique elements in the
    # group"; transform broadcasts that per-group scalar to every row in the
    # group. The result is an integer count regardless of the input dtype.
    distinct = {}
    for group, value in zip(p["groups"], p["values"]):
        distinct.setdefault(group, set()).add(value)
    return [len(distinct[group]) for group in p["groups"]]
