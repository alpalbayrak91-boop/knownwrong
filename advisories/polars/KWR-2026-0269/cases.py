"""Grouped Binary arg_min/arg_max return null instead of in-group indices."""


def cases():
    return [
        # Bytes are represented as latin-1 strings in payloads and encoded in observed().
        ("binary arg_max, two groups", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"],
          "op": "arg_max", "binary": True}),
        ("binary arg_min, two groups", True,
         {"key": ["a", "a", "b"], "val": ["x", "y", "z"],
          "op": "arg_min", "binary": True}),
        ("binary arg_max, single-element groups", True,
         {"key": ["a", "b"], "val": ["x", "y"],
          "op": "arg_max", "binary": True}),
        ("binary arg_min, single-element groups", True,
         {"key": ["a", "b"], "val": ["x", "y"],
          "op": "arg_min", "binary": True}),
        ("binary arg_max, group containing a null", True,
         {"key": ["a", "a", "b"], "val": ["x", None, "z"],
          "op": "arg_max", "binary": True}),

        # Near misses: other dtypes and multi-element String groups use working kernels.
        ("string arg_max, all groups multi-element", False,
         {"key": ["a", "a", "b", "b"], "val": ["x", "y", "z", "w"],
          "op": "arg_max", "binary": False}),
        ("string arg_min, all groups multi-element", False,
         {"key": ["a", "a", "b", "b"], "val": ["x", "y", "z", "w"],
          "op": "arg_min", "binary": False}),
        ("int arg_max, single-element group", False,
         {"key": ["a", "a", "b"], "val": [10, 20, 30],
          "op": "arg_max", "binary": False}),
        ("int arg_min, single-element group", False,
         {"key": ["a", "a", "b"], "val": [10, 20, 30],
          "op": "arg_min", "binary": False}),

        # With no non-null value in any group, null is the correct index on every release.
        ("binary arg_max, only all-null groups", False,
         {"key": ["a", "a", "b"], "val": [None, None, None],
          "op": "arg_max", "binary": True}),
    ]


def expected(p):
    # Issue #27171's documented rule: "arg_max / arg_min in group_by should return
    # the relative position within the group (0-based)". Nulls are ignored when
    # choosing the extreme; an all-null group has no such position and yields null.
    keys, vals, op = p["key"], p["val"], p["op"]
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)

    out = []
    for key in keys:  # maintain_order=True uses first-seen group order.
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
        # Explicit dtype also keeps the all-null near miss a Binary column.
        val = pl.Series("val", vals, dtype=pl.Binary)
    else:
        val = pl.Series("val", vals)

    df = pl.DataFrame({"key": p["key"], "val": val})
    aggregation = getattr(pl.col("val"), p["op"])()
    result = df.group_by("key", maintain_order=True).agg(aggregation)
    return [None if v is None else int(v) for v in result["val"].to_list()]
