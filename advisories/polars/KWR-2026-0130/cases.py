"""polars: join(maintain_order=...).head(n) followed by an order-insensitive step takes the wrong rows."""


def cases():
    return [
        # left rows [1, 0] -> maintained order gives w=[2, 1]; head(1) must keep [2].
        # The engine's internal order gives w=[1, 2], so head(1) keeps [1] instead.
        ("head(1) then sort, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "maintain_order": "left",
          "slice": ["head", 1], "then": "sort"}),
        ("head(1) then sum, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "maintain_order": "left",
          "slice": ["head", 1], "then": "sum"}),
        ("tail(1) then sort, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "maintain_order": "left",
          "slice": ["tail", 1], "then": "sort"}),
        ("head(1) then unique, maintain_order=left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "maintain_order": "left",
          "slice": ["head", 1], "then": "unique"}),
        # Near misses: the slice is the final output, so the maintained order is kept.
        ("head(1) alone, maintain_order=left", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "maintain_order": "left",
          "slice": ["head", 1], "then": "none"}),
        # Near miss: maintain_order="right" keeps the right frame's order, which here
        # coincides with the engine's internal order, so head(1) is right either way.
        ("head(1) then sort, maintain_order=right", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "maintain_order": "right",
          "slice": ["head", 1], "then": "sort"}),
        # Near miss: head(2) keeps every row, so the order cannot change the result.
        ("head(2) then sort, maintain_order=left", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "maintain_order": "left",
          "slice": ["head", 2], "then": "sort"}),
    ]


def observed(p):
    import polars as pl

    left = pl.LazyFrame({"k": p["left"]})
    right = pl.LazyFrame({"k": p["right"], "w": p["w"]})
    q = left.join(right, on="k", maintain_order=p["maintain_order"])
    how, n = p["slice"]
    q = getattr(q, how)(n)
    if p["then"] == "sort":
        q = q.sort("w")
    elif p["then"] == "sum":
        q = q.select(pl.col("w").sum())
    elif p["then"] == "unique":
        q = q.unique()
    return q.collect(engine="in-memory")["w"].to_list()


def expected(p):
    # maintain_order="left" means the join output keeps the left frame's row order, so the
    # first n rows are the first n left rows matched against the right frame. The order-
    # insensitive step on top (sort / sum / unique) must be applied to exactly those rows.
    # maintain_order="right" means the output keeps the right frame's row order, so the
    # first n rows are the first n right rows matched against the left frame.
    right = dict(zip(p["right"], p["w"]))
    if p["maintain_order"] == "left":
        rows = [right[k] for k in p["left"] if k in right]
    else:
        left_keys = set(p["left"])
        rows = [w for k, w in zip(p["right"], p["w"]) if k in left_keys]
    how, n = p["slice"]
    if how == "head":
        rows = rows[:n]
    elif how == "tail":
        rows = rows[-n:]
    if p["then"] == "sort":
        return sorted(rows)
    if p["then"] == "sum":
        return [sum(rows)]
    if p["then"] == "unique":
        return sorted(set(rows))
    return rows
