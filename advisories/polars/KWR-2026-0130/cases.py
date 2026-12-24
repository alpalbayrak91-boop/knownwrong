"""polars: join(maintain_order=...).head(n) followed by an order-insensitive step takes the wrong rows."""


def cases():
    return [
        ("head(1) then sort, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["head", 1], "then": "sort"}),
        ("head(1) then sum, maintain_order=left_right", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left_right", "slice": ["head", 1], "then": "sum"}),
        ("tail(1) then sort, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["tail", 1], "then": "sort"}),
        ("head(1) then unique, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["head", 1], "then": "unique"}),
        ("head(1) then group_by, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["head", 1], "then": "group_by"}),
        ("full join, head(1) then sort, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "full",
          "maintain_order": "left", "slice": ["head", 1], "then": "sort"}),
        ("head(1) alone, maintain_order=left", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["head", 1], "then": "none"}),
        ("head(1) then sort, maintain_order=right (matches internal)", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "right", "slice": ["head", 1], "then": "sort"}),
        ("head(2) then sort, maintain_order=left (full window)", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["head", 2], "then": "sort"}),
    ]


def observed(p):
    import polars as pl

    left = pl.LazyFrame({"k": p["left"]})
    right = pl.LazyFrame({"k": p["right"], "w": p["w"]})
    q = left.join(right, on="k", how=p.get("how", "inner"), maintain_order=p["maintain_order"])
    how, *args = p["slice"]
    if how == "slice":
        q = q.slice(args[0], args[1])
    else:
        q = getattr(q, how)(args[0])
    then = p["then"]
    if then == "sort":
        q = q.sort("w")
    elif then == "sum":
        q = q.select(pl.col("w").sum())
    elif then == "min":
        q = q.select(pl.col("w").min())
    elif then == "unique":
        q = q.unique()
    elif then == "group_by":
        q = q.group_by("k").agg(pl.col("w").sum())
    elif then == "count":
        q = q.select(pl.len().alias("w"))
    out = q.collect(engine="in-memory")["w"].to_list()
    return sorted(out) if then in ("unique", "group_by") else out


def expected(p):
    right = dict(zip(p["right"], p["w"]))
    if p["maintain_order"] in ("left", "left_right"):
        rows = [right[k] for k in p["left"] if k in right]
    else:
        left_keys = set(p["left"])
        rows = [w for k, w in zip(p["right"], p["w"]) if k in left_keys]
    how, *args = p["slice"]
    if how == "head":
        rows = rows[:args[0]]
    elif how == "tail":
        rows = rows[-args[0]:] if args[0] > 0 else []
    elif how == "slice":
        rows = rows[args[0]:args[0] + args[1]]
    then = p["then"]
    if then == "sort":
        return sorted(rows)
    if then == "sum":
        return [sum(rows)]
    if then == "min":
        return [min(rows)] if rows else [None]
    if then == "unique":
        return sorted(set(rows))
    if then == "group_by":
        return sorted(rows)
    if then == "count":
        return [len(rows)]
    return rows
