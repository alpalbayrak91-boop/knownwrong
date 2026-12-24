"""Grouped arg_min/arg_max fail on Binary columns and single-element String groups."""


def cases():
    return [
        # Bytes are represented as latin-1 strings in payloads and encoded in observed().
        ("binary arg_max, two groups", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"],
          "op": "arg_max", "dtype": "Binary"}),
        ("binary arg_min, two groups", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"],
          "op": "arg_min", "dtype": "Binary"}),
        ("binary arg_max, group containing a null", True,
         {"key": ["a", "a", "b"], "val": ["x", None, "z"],
          "op": "arg_max", "dtype": "Binary"}),
        ("string arg_max, single-element group after row 0", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"],
          "op": "arg_max", "dtype": "String"}),
        ("string arg_min, single-element group with null elsewhere", True,
         {"key": ["a", "a", "b", "c"], "val": ["x", None, "z", "w"],
          "op": "arg_min", "dtype": "String"}),

        # Near misses: multi-element String groups, row-0-only single String,
        # no-null String arg_min, Int64, and all-null Binary.
        ("string arg_max, all groups multi-element", False,
         {"key": ["a", "a", "b", "b"], "val": ["x", "y", "z", "w"],
          "op": "arg_max", "dtype": "String"}),
        ("string arg_max, single-element group only at row 0", False,
         {"key": ["a", "b", "b"], "val": ["x", "y", "z"],
          "op": "arg_max", "dtype": "String"}),
        ("string arg_min, single-element group with no nulls", False,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"],
          "op": "arg_min", "dtype": "String"}),
        ("int arg_max, single-element group", False,
         {"key": ["a", "a", "b"], "val": [10, 20, 30],
          "op": "arg_max", "dtype": "Int64"}),
        ("binary arg_max, only all-null groups", False,
         {"key": ["a", "a", "b"], "val": [None, None, None],
          "op": "arg_max", "dtype": "Binary"}),
    ]


def expected(p):
    # Documented rule: arg_max / arg_min in group_by returns the 0-based relative
    # position within the group; nulls are ignored and all-null groups yield null.
    keys, vals, op = p["key"], p["val"], p["op"]
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)

    out = []
    for key in keys:
        if key not in groups:
            continue
        indices = groups.pop(key)
        valid = [i for i in indices if vals[i] is not None]
        if not valid:
            out.append(None)
            continue
        best = valid[0]
        for i in valid[1:]:
            if (vals[i] > vals[best]) if op == "arg_max" else (vals[i] < vals[best]):
                best = i
        out.append(indices.index(best))
    return out


def observed(p):
    import polars as pl

    vals = p["val"]
    dtype = p["dtype"]
    if dtype == "Binary":
        vals = [None if v is None else v.encode("latin-1") for v in vals]
        val = pl.Series("val", vals, dtype=pl.Binary)
    elif dtype == "String":
        val = pl.Series("val", vals, dtype=pl.String)
    else:
        val = pl.Series("val", vals, dtype=pl.Int64)

    df = pl.DataFrame({"key": p["key"], "val": val})
    aggregation = getattr(pl.col("val"), p["op"])()
    result = df.group_by("key", maintain_order=True).agg(aggregation)
    return [None if v is None else int(v) for v in result["val"].to_list()]
