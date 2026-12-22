"""pandas.Series.truncate drops all rows when the index has a single unique value inside the bounds."""


def cases():
    return [
        ("series, one unique date inside bounds", True,
         {"kind": "series", "index": ["2021-06-29"] * 5, "values": [0, 0, 0, 0, 0],
          "before": "2021-06-28", "after": "2021-07-01"}),
        ("series, one unique int inside bounds", True,
         {"kind": "series", "index": [3, 3, 3], "values": [1, 2, 3],
          "before": 1, "after": 5}),
        ("dataframe, one unique date inside bounds", True,
         {"kind": "dataframe", "index": ["2021-06-29"] * 4, "values": [10, 20, 30, 40],
          "before": "2021-06-28", "after": "2021-07-01"}),
        ("series, two unique dates inside bounds", False,
         {"kind": "series", "index": ["2021-06-29", "2021-06-29", "2021-06-01"], "values": [0, 0, 0],
          "before": "2021-06-28", "after": "2021-07-01"}),
        ("series, one unique date outside bounds", False,
         {"kind": "series", "index": ["2021-06-29"] * 5, "values": [0, 0, 0, 0, 0],
          "before": "2021-07-01", "after": "2021-07-05"}),
        ("series, one unique int outside bounds", False,
         {"kind": "series", "index": [3, 3, 3], "values": [1, 2, 3],
          "before": 5, "after": 9}),
    ]


def expected(p):
    # truncate keeps exactly the rows whose index value lies in [before, after]
    # (pandas docs: "Truncate all rows before this index value" / "after this index value").
    # With a single unique index value, either all rows are kept or none are.
    lo, hi = p["before"], p["after"]
    keep = [v for v in p["values"] if lo <= p["index"][p["values"].index(v)] <= hi]
    # index lookup above is ambiguous for repeated values, so compute directly by position
    keep = [val for i, val in enumerate(p["values"]) if lo <= p["index"][i] <= hi]
    return keep


def observed(p):
    import pandas as pd
    if p["kind"] == "series":
        obj = pd.Series(p["values"], index=p["index"])
        return obj.truncate(p["before"], p["after"]).tolist()
    obj = pd.DataFrame({"v": p["values"]}, index=p["index"])
    return obj.truncate(p["before"], p["after"])["v"].tolist()
