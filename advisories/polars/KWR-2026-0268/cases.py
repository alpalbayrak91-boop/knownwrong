"""Grouped join_asof treats a null right-hand `by` value as the zero physical default."""
from datetime import date, datetime


def _encode_groups(groups, gtype):
    if gtype == "date":
        return [None if g is None else (date(1970, 1, 1) if g == 0 else date(2020, 1, 1)) for g in groups]
    if gtype == "datetime":
        return [None if g is None else (datetime(1970, 1, 1) if g == 0 else datetime(2020, 1, 1)) for g in groups]
    return groups


def cases():
    return [
        ("nearest, group=0, own group has only a null key", True, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, 0]},
            "strategy": "nearest", "allow_exact": True, "lazy": False, "group_dtype": "i64", "multi_by": False,
        }),
        ("backward, group=0, multi-row left, Date by= epoch", True, {
            "left": {"index": [1, 2], "key": [1.0, 2.0], "group": [0, 1]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, 0]},
            "strategy": "backward", "allow_exact": True, "lazy": False, "group_dtype": "date", "multi_by": False,
        }),
        ("forward, group=False, LazyFrame, Boolean by=", True, {
            "left": {"index": [1], "key": [1.0], "group": [False]},
            "right": {"index": [2, 3], "key": [2.0, None], "group": [None, False]},
            "strategy": "forward", "allow_exact": True, "lazy": True, "group_dtype": "bool", "multi_by": False,
        }),
        ("nearest, group=0.0, null group closer than own group", True, {
            "left": {"index": [1], "key": [1.0], "group": [0.0]},
            "right": {"index": [2, 3], "key": [0.0, 0.9], "group": [0.0, None]},
            "strategy": "nearest", "allow_exact": True, "lazy": False, "group_dtype": "f64", "multi_by": False,
        }),
        ("nearest, group=1, null group does not match non-zero group", False, {
            "left": {"index": [1], "key": [1.0], "group": [1]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, 1]},
            "strategy": "nearest", "allow_exact": True, "lazy": False, "group_dtype": "i64", "multi_by": False,
        }),
        ("nearest, String by='' unaffected", False, {
            "left": {"index": [1], "key": [1.0], "group": [""]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, ""]},
            "strategy": "nearest", "allow_exact": True, "lazy": False, "group_dtype": "str", "multi_by": False,
        }),
        ("nearest, multi-column by=['group', 'g2'] unaffected", False, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, 0]},
            "strategy": "nearest", "allow_exact": True, "lazy": False, "group_dtype": "i64", "multi_by": True,
        }),
        ("nearest, group=0, own group closer than null group", False, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, 0.8], "group": [None, 0]},
            "strategy": "nearest", "allow_exact": True, "lazy": False, "group_dtype": "i64", "multi_by": False,
        }),
    ]


def observed(p):
    import polars as pl

    dtype_map = {
        "i64": pl.Int64, "i32": pl.Int32, "u32": pl.UInt32, "f64": pl.Float64,
        "bool": pl.Boolean, "str": pl.String, "date": pl.Date, "datetime": pl.Datetime("us"),
    }
    gtype_name = p.get("group_dtype", "i64")
    gtype = dtype_map[gtype_name]
    ldata = {
        "index": p["left"]["index"],
        "key": p["left"]["key"],
        "group": _encode_groups(p["left"]["group"], gtype_name),
    }
    rdata = {
        "index": p["right"]["index"],
        "key": p["right"]["key"],
        "group": _encode_groups(p["right"]["group"], gtype_name),
    }
    schema = {"index": pl.Int64, "key": pl.Float64, "group": gtype}
    if p.get("multi_by", False):
        ldata["g2"] = [0] * len(ldata["index"])
        rdata["g2"] = [0] * len(rdata["index"])
        schema["g2"] = pl.Int64
        by_arg = ["group", "g2"]
    else:
        by_arg = "group"
    left = pl.DataFrame(ldata, schema=schema)
    right = pl.DataFrame(rdata, schema=schema)
    kw = {
        "on": "key",
        "by": by_arg,
        "strategy": p["strategy"],
        "allow_exact_matches": p.get("allow_exact", True),
        "check_sortedness": False,
    }
    if p.get("lazy", False):
        out = left.lazy().join_asof(right.lazy(), **kw).collect()
    else:
        out = left.join_asof(right, **kw)
    return out["index_right"].to_list()


def expected(p):
    left, right = p["left"], p["right"]
    strategy = p["strategy"]
    allow_exact = p.get("allow_exact", True)
    result = []
    for i in range(len(left["index"])):
        lk, lg = left["key"][i], left["group"][i]
        best = None
        if lk is not None and lg is not None:
            for j in range(len(right["index"])):
                rg, rk = right["group"][j], right["key"][j]
                if rg is None or rk is None or rg != lg:
                    continue
                if strategy == "backward":
                    if rk > lk or (not allow_exact and rk == lk):
                        continue
                    dist = lk - rk
                elif strategy == "forward":
                    if rk < lk or (not allow_exact and rk == lk):
                        continue
                    dist = rk - lk
                else:
                    if not allow_exact and rk == lk:
                        continue
                    dist = abs(rk - lk)
                if best is None or ((dist < best[0]) if strategy == "forward" else (dist <= best[0])):
                    best = (dist, right["index"][j])
        result.append(None if best is None else best[1])
    return result
