"""polars: slice after a maintain_order join slices before sorting with the optimizer on."""


def cases():
    return [
        ("left_right, slice(1,1)", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "left_right", "offset": 1, "length": 1}),
        ("left_right, slice(0,1)", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "left_right", "offset": 0, "length": 1}),
        ("left, slice(1,1)", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "left", "offset": 1, "length": 1}),
        ("right_left, slice(1,2) PR case", True,
         {"left": {"a": [1, 0, 2, 0, 1], "s": ["k", "k", "k", "k", "k"]},
          "right": {"a": [0, 1, 2]},
          "how": "inner", "order": "right_left", "offset": 1, "length": 2}),
        ("full join, left_right, slice(1,1)", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "full", "order": "left_right", "offset": 1, "length": 1}),
        ("left_right, slice(1,1) with filter", True,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "left_right", "offset": 1, "length": 1, "filter": True}),
        ("left_right, slice(0,2) full window", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "left_right", "offset": 0, "length": 2}),
        ("left_right, no slice", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "left_right", "offset": None, "length": None}),
        ("left_right, slice past the end", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "left_right", "offset": 5, "length": 1}),
        ("maintain_order=none, slice(1,1)", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "none", "offset": 1, "length": 1}),
    ]


def observed(p):
    import polars as pl
    lf1 = pl.LazyFrame(p["left"])
    lf2 = pl.LazyFrame(p["right"])
    q = lf1.join(lf2, on="a", how=p.get("how", "inner"), maintain_order=p["order"])
    if p.get("filter"):
        q = q.filter(pl.col("s") == "k")
    if p["offset"] is not None:
        q = q.slice(p["offset"], p["length"])
    df = q.collect(engine=p.get("engine", "in-memory"))
    out = [None if v is None else int(v) for v in df["a"].to_list()]
    return sorted(out) if p["order"] == "none" else out


def expected(p):
    left_a = list(p["left"]["a"])
    right_a = list(p["right"]["a"])
    order = p["order"]
    if order == "none":
        joined = sorted(r for r in right_a for l in left_a if l == r)
    elif order in ("left", "left_right"):
        joined = [l for l in left_a for r in right_a if l == r]
    else:
        joined = [r for r in right_a for l in left_a if l == r]
    if p.get("filter"):
        joined = list(joined)
    if p["offset"] is None:
        return joined
    off, ln = p["offset"], p["length"]
    if off < 0:
        off = max(0, len(joined) + off)
    out = joined[off:off + ln]
    return sorted(out) if order == "none" else out
