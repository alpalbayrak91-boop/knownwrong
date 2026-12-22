"""polars: slice after a maintain_order="left_right" join returns the wrong row with the optimizer on."""


def cases():
    return [
        ("left_right, slice(1,1)", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "order": "left_right", "offset": 1, "length": 1}),
        ("left_right, slice(0,1)", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "order": "left_right", "offset": 0, "length": 1}),
        ("left_right, three rows, slice(1,2)", True,
         {"left": {"a": [2, 0, 1], "s": ["k", "k", "k"]}, "right": {"a": [0, 1, 2]},
          "order": "left_right", "offset": 1, "length": 2}),
        ("left_right, slice(1,1) with filter", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "order": "left_right", "offset": 1, "length": 1, "filter": True}),
        ("left_right, slice(0,2) full window", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "order": "left_right", "offset": 0, "length": 2}),
        ("left_right, no slice", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "order": "left_right", "offset": None, "length": None}),
        ("left_right, slice past the end", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "order": "left_right", "offset": 5, "length": 1}),
    ]


def observed(p):
    import polars as pl
    lf1 = pl.LazyFrame(p["left"])
    lf2 = pl.LazyFrame(p["right"])
    q = lf1.join(lf2, on="a", maintain_order=p["order"])
    if p.get("filter"):
        q = q.filter(pl.col("s") == "k")
    if p["offset"] is not None:
        q = q.slice(p["offset"], p["length"])
    df = q.collect()
    return [int(v) for v in df["a"].to_list()]


def expected(p):
    # maintain_order="left_right" keeps the left frame's row order; the join is on "a"
    # and every left row matches exactly one right row, so the joined "a" column is
    # simply the left "a" column in its original order. A slice then takes a contiguous
    # window of that list.
    a = list(p["left"]["a"])
    if p.get("filter"):
        a = [v for v, s in zip(p["left"]["a"], p["left"]["s"]) if s == "k"]
    if p["offset"] is None:
        return a
    return a[p["offset"]:p["offset"] + p["length"]]
