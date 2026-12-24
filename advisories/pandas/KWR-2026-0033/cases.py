"""pandas Series/DataFrame.truncate swaps bounds when an axis has length > 1 and one unique value."""


def cases():
    return [
        ("series, one unique date inside both bounds", True,
         {"kind": "series", "axis": 0, "index": ["2021-06-29"] * 5, "values": [0, 0, 0, 0, 0],
          "before": "2021-06-28", "after": "2021-07-01"}),
        ("series, one unique int, before only inside", True,
         {"kind": "series", "axis": 0, "index": [3, 3, 3], "values": [1, 2, 3],
          "before": 1, "after": None}),
        ("series, one unique int, before only outside (kept wrongly)", True,
         {"kind": "series", "axis": 0, "index": [3, 3, 3], "values": [1, 2, 3],
          "before": 5, "after": None}),
        ("dataframe axis=1, one unique int inside bounds", True,
         {"kind": "dataframe", "axis": 1, "index": [3, 3, 3], "values": [10, 20, 30],
          "before": 1, "after": 5}),
        ("series, two unique increasing dates inside bounds", False,
         {"kind": "series", "axis": 0, "index": ["2021-06-01", "2021-06-29", "2021-06-29"], "values": [1, 2, 3],
          "before": "2021-06-28", "after": "2021-07-01"}),
        ("series, length 1 inside bounds", False,
         {"kind": "series", "axis": 0, "index": [3], "values": [1],
          "before": 1, "after": 5}),
        ("series, one unique int equal to both bounds", False,
         {"kind": "series", "axis": 0, "index": [3, 3, 3], "values": [1, 2, 3],
          "before": 3, "after": 3}),
        ("series, one unique int outside both bounds", False,
         {"kind": "series", "axis": 0, "index": [3, 3, 3], "values": [1, 2, 3],
          "before": 5, "after": 9}),
    ]


def expected(p):
    lo, hi = p["before"], p["after"]
    out = []
    for k, val in zip(p["index"], p["values"]):
        if lo is not None and k < lo:
            continue
        if hi is not None and k > hi:
            continue
        out.append(val)
    return out


def observed(p):
    import pandas as pd

    if p["kind"] == "series":
        obj = pd.Series(p["values"], index=p["index"])
        return obj.truncate(p["before"], p["after"]).tolist()
    if p.get("axis", 0) == 1:
        obj = pd.DataFrame([p["values"]], columns=p["index"])
        return obj.truncate(p["before"], p["after"], axis=1).iloc[0].tolist()
    obj = pd.DataFrame({"v": p["values"]}, index=p["index"])
    return obj.truncate(p["before"], p["after"])["v"].tolist()
