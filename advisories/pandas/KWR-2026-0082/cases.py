"""GroupBy min/max on nullable Int64/UInt64 rounds values outside float64 precision."""


def cases():
    ts = 1618556707013635762
    return [
        ("df.agg min, Int64, ts not representable in float64", True,
         {"target": "frame", "method": "agg", "op": "min", "dtype": "Int64", "groups": [1, 1], "values": [ts, ts + 1]}),
        ("s.max, UInt64, 2**62 + 1", True,
         {"target": "series", "method": "direct", "op": "max", "dtype": "UInt64", "groups": [1, 1], "values": [2**62 + 1, 2**62 + 3]}),
        ("s.transform min, Int64 with NA, 2**53 + 1", True,
         {"target": "series", "method": "transform", "op": "min", "dtype": "Int64", "groups": [1, 1, 1], "values": [None, 2**53 + 1, 2**53 + 3]}),
        ("df.min, int64 (non-nullable) is exact", False,
         {"target": "frame", "method": "direct", "op": "min", "dtype": "int64", "groups": [1, 1], "values": [ts, ts + 1]}),
        ("s.max, Int64, values below 2**53 are exact", False,
         {"target": "series", "method": "direct", "op": "max", "dtype": "Int64", "groups": [1, 1], "values": [2**53 - 3, 2**53 - 1]}),
        ("df.agg min, Int64, 2**53 + 2 is exact in float64", False,
         {"target": "frame", "method": "agg", "op": "min", "dtype": "Int64", "groups": [1, 1], "values": [2**53 + 2, 2**53 + 4]}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"g": p["groups"], "v": pd.array(p["values"], dtype=p["dtype"])})
    gb = df.groupby("g")
    obj = gb["v"] if p["target"] == "series" else gb
    m, op = p["method"], p["op"]
    if m == "direct":
        res = getattr(obj, op)()
    elif m == "agg":
        res = obj.agg(op) if p["target"] == "series" else obj.agg({"v": op})
    elif m == "transform":
        res = obj.transform(op)
    else:
        raise ValueError(m)
    vals = res["v"].tolist() if p["target"] == "frame" else res.tolist()
    return [None if pd.isna(x) else int(x) for x in vals]


def expected(p):
    groups = p["groups"]
    vals = p["values"]
    op = p["op"]

    def grp_val(g):
        present = [v for v, gg in zip(vals, groups) if gg == g and v is not None]
        if not present:
            return None
        return min(present) if op == "min" else max(present)

    if p["method"] == "transform":
        return [grp_val(g) for g in groups]
    return [grp_val(g) for g in sorted(set(groups))]
