import random

ZERO_VAL = {"i64": 0, "i32": 0, "u32": 0, "f64": 0.0, "bool": False, "str": "", "date": 0, "datetime": 0}
NONZERO_VAL = {"i64": 1, "i32": 1, "u32": 1, "f64": 1.0, "bool": True, "str": "a", "date": 1, "datetime": 1}


def _best_match(lk, strategy, allow_exact, candidates):
    best = None
    for pos, rk, ridx in candidates:
        if rk is None or lk is None:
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
            best = (dist, pos, ridx)
    return best


def sample(rng: random.Random):
    gtype = rng.choice(["i64", "i32", "u32", "f64", "bool", "date", "datetime", "str"])
    multi_by = rng.random() < 0.15
    strategy = rng.choice(["nearest", "backward", "forward"])
    allow_exact = rng.choice([True, False])
    lazy = rng.choice([True, False])
    z, nz = ZERO_VAL[gtype], NONZERO_VAL[gtype]

    n_left = rng.randint(1, 3)
    left_keys = sorted(rng.choices([0.0, 1.0, 2.0, 3.0, 4.0], k=n_left))
    left_groups = [rng.choice([z, z, nz, None]) for _ in range(n_left)]

    n_right = rng.randint(1, 4)
    right_keys = sorted(rng.choices([0.0, 1.0, 2.0, 3.0, 4.0], k=n_right))
    if rng.random() < 0.15:
        right_keys[-1] = None
    right_groups = [rng.choice([None, None, z, nz]) for _ in range(n_right)]

    return {
        "left": {"index": list(range(1, n_left + 1)), "key": left_keys, "group": left_groups},
        "right": {"index": list(range(10, 10 + n_right)), "key": right_keys, "group": right_groups},
        "strategy": strategy,
        "allow_exact": allow_exact,
        "lazy": lazy,
        "group_dtype": gtype,
        "multi_by": multi_by,
    }


def applies(p):
    gtype = p.get("group_dtype", "i64")
    if gtype == "str" or p.get("multi_by", False):
        return False
    zero = ZERO_VAL[gtype]
    strategy = p["strategy"]
    allow_exact = p.get("allow_exact", True)
    left, right = p["left"], p["right"]

    if not any(g is None for g in right["group"]):
        return False

    own_cands = [
        (j, right["key"][j], right["index"][j])
        for j in range(len(right["index"]))
        if right["group"][j] is not None and type(right["group"][j]) is type(zero) and right["group"][j] == zero
    ]
    buggy_cands = [
        (j, right["key"][j], right["index"][j])
        for j in range(len(right["index"]))
        if right["group"][j] is None or (type(right["group"][j]) is type(zero) and right["group"][j] == zero)
    ]

    for i in range(len(left["index"])):
        lk, lg = left["key"][i], left["group"][i]
        if lg is None or type(lg) is not type(zero) or lg != zero or lk is None:
            continue
        best_own = _best_match(lk, strategy, allow_exact, own_cands)
        best_buggy = _best_match(lk, strategy, allow_exact, buggy_cands)
        if best_buggy is not None and (best_own is None or best_buggy[2] != best_own[2]):
            return True
    return False


def workaround(p):
    from datetime import date, datetime
    import polars as pl

    dtype_map = {
        "i64": pl.Int64, "i32": pl.Int32, "u32": pl.UInt32, "f64": pl.Float64,
        "bool": pl.Boolean, "str": pl.String, "date": pl.Date, "datetime": pl.Datetime("us"),
    }
    gtype_name = p.get("group_dtype", "i64")
    gtype = dtype_map[gtype_name]
    def enc(gs):
        if gtype_name == "date":
            return [None if g is None else (date(1970, 1, 1) if g == 0 else date(2020, 1, 1)) for g in gs]
        if gtype_name == "datetime":
            return [None if g is None else (datetime(1970, 1, 1) if g == 0 else datetime(2020, 1, 1)) for g in gs]
        return gs
    ldata = {"index": p["left"]["index"], "key": p["left"]["key"], "group": enc(p["left"]["group"])}
    rdata = {"index": p["right"]["index"], "key": p["right"]["key"], "group": enc(p["right"]["group"])}
    schema = {"index": pl.Int64, "key": pl.Float64, "group": gtype}
    if p.get("multi_by", False):
        ldata["g2"] = [0] * len(ldata["index"])
        rdata["g2"] = [0] * len(rdata["index"])
        schema["g2"] = pl.Int64
        by_arg = ["group", "g2"]
    else:
        by_arg = "group"
    left = pl.DataFrame(ldata, schema=schema)
    right = pl.DataFrame(rdata, schema=schema).filter(pl.col("group").is_not_null())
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
