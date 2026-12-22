"""pandas groupby().agg('min'/'max') on nullable Int64 rounds values not exactly representable in float64."""


def cases():
    ts = 1618556707013635762
    return [
        ("min, Int64, ts not representable in float64", True,
         {"dtype": "Int64", "agg": "min", "values": [ts, ts + 1]}),
        ("max, Int64, ts not representable in float64", True,
         {"dtype": "Int64", "agg": "max", "values": [ts, ts + 1]}),
        ("min, Int64, 2**53 + 1", True,
         {"dtype": "Int64", "agg": "min", "values": [2 ** 53 + 1, 2 ** 53 + 3]}),
        ("max, Int64, 2**53 + 1", True,
         {"dtype": "Int64", "agg": "max", "values": [2 ** 53 + 1, 2 ** 53 + 3]}),
        ("min, int64 (non-nullable) is exact", False,
         {"dtype": "int64", "agg": "min", "values": [ts, ts + 1]}),
        ("max, int64 (non-nullable) is exact", False,
         {"dtype": "int64", "agg": "max", "values": [ts, ts + 1]}),
        ("min, Int64, values below 2**53 are exact", False,
         {"dtype": "Int64", "agg": "min", "values": [2 ** 53 - 3, 2 ** 53 - 1]}),
        ("max, Int64, values below 2**53 are exact", False,
         {"dtype": "Int64", "agg": "max", "values": [2 ** 53 - 3, 2 ** 53 - 1]}),
        ("min, Int64, 2**53 + 2 is exactly representable", False,
         {"dtype": "Int64", "agg": "min", "values": [2 ** 53 + 2, 2 ** 53 + 4]}),
        ("max, Int64, 2**53 + 2 is exactly representable", False,
         {"dtype": "Int64", "agg": "max", "values": [2 ** 53 + 2, 2 ** 53 + 4]}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame({"id": [1] * len(p["values"]), "v": p["values"]})
    df["v"] = pd.array(df["v"], dtype=p["dtype"])
    out = df.groupby("id").agg({"v": p["agg"]})
    return int(out["v"].iloc[0])


def expected(p):
    # min/max of a group is simply the smallest/largest of its integer values;
    # no rounding is involved, whatever the storage dtype.
    vals = p["values"]
    return min(vals) if p["agg"] == "min" else max(vals)
