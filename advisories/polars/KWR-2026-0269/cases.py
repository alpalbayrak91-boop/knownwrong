"""Grouped Binary arg_min/arg_max return null; single-element String groups return wrong indices."""


def cases():
    return [
        # Bytes are represented as latin-1 strings in the payload and encoded in observed().
        ("binary arg_max, two groups", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"], "op": "arg_max", "binary": True}),
        ("binary arg_min, two groups", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"], "op": "arg_min", "binary": True}),
        ("binary arg_max, single-element groups", True,
         {"key": ["a", "b"], "val": ["x", "y"], "op": "arg_max", "binary": True}),
        # Group b has one row at global index 2, but its in-group index is 0.
        ("string arg_max, single-element group", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"], "op": "arg_max", "binary": False}),
        # Group b is valid and singleton; the null belongs to multi-row group a.
        # The array-wide null flag incorrectly makes the old singleton path return null for b.
        ("string arg_min, valid singleton with null elsewhere", True,
         {"key": ["a", "a", "b"], "val": ["x", None, "z"], "op": "arg_min", "binary": False}),
        # Near misses: multi-element String groups and numeric columns use correct paths.
        ("string arg_max, all groups multi-element", False,
         {"key": ["a", "a", "b", "b"], "val": ["x", "y", "z", "w"], "op": "arg_max", "binary": False}),
        ("string arg_min, all groups multi-element", False,
         {"key": ["a", "a", "b", "b"], "val": ["x", "y", "z", "w"], "op": "arg_min", "binary": False}),
        ("string arg_min, single-element group, no nulls", False,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"], "op": "arg_min", "binary": False}),
        ("int arg_max, single-element group", False,
         {"key": ["a", "a", "b"], "val": [10, 20, 30], "op": "arg_max", "binary": False}),
        ("int arg_min, single-element group", False,
         {"key": ["a", "a", "b"], "val": [10, 20, 30], "op": "arg_min", "binary": False}),
    ]


def expected(p):
    # Documented rule (issue #27171, "Expected behavior"): grouped arg_min/arg_max
    # return the 0-based position of the extreme value within its group, matching
    # numeric and boolean columns. Extrema ignore nulls; an all-null group yields null.
    keys, vals, op = p["key"], p["val"], p["op"]
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)

    out = []
    for key in keys:  # maintain_order=True uses first-seen group order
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
    if p["binary"]:
        vals = [None if v is None else v.encode("latin-1") for v in vals]
    df = pl.DataFrame({"key": p["key"], "val": vals})
    aggregation = getattr(pl.col("val"), p["op"])()
    result = df.group_by("key", maintain_order=True).agg(aggregation)
    return [None if v is None else int(v) for v in result["val"].to_list()]
