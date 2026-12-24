"""polars: slice after a maintain_order join slices before sorting with the optimizer on."""


def _slice_bounds(total, offset, length):
    if offset >= 0:
        start = min(total, offset)
        end = min(total, offset + length)
    else:
        raw = total + offset
        if raw < 0:
            start = 0
            end = min(total, max(0, length + raw))
        else:
            start = raw
            end = min(total, raw + length)
    return start, max(start, end)


def _sort_opt(vals):
    return sorted(vals, key=lambda v: (v is None, 0 if v is None else v))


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
        ("right_left, slice(1,2)", True,
         {"left": {"a": [1, 0, 2, 0, 1], "s": ["k", "k", "k", "k", "k"]},
          "right": {"a": [0, 1, 2]},
          "how": "inner", "order": "right_left", "offset": 1, "length": 2}),
        ("full join, left_right, slice(1,1) with unmatched keys", True,
         {"left": {"a": [2, 1, 0], "s": ["k", "k", "k"]}, "right": {"a": [0, 3]},
          "how": "full", "order": "left_right", "offset": 1, "length": 1}),
        ("left_right, slice(1,1) with filter dropping rows", True,
         {"left": {"a": [2, 1, 0], "s": ["m", "k", "k"]}, "right": {"a": [0, 1, 2]},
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
        ("maintain_order=none, full window", False,
         {"left": {"a": [1, 0], "s": ["k", "k"]}, "right": {"a": [0, 1]},
          "how": "inner", "order": "none", "offset": 0, "length": 2}),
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
    return _sort_opt(out) if p["order"] == "none" else out


def _joined_left_keys(p):
    left_a = list(p["left"]["a"])
    left_s = list(p["left"]["s"])
    right_a = list(p["right"]["a"])
    how = p.get("how", "inner")
    order = p["order"]
    use_filter = p.get("filter", False)

    rows = []
    if order in ("left", "left_right", "none"):
        matched_r = set()
        for lval, sval in zip(left_a, left_s):
            hits = [j for j, rval in enumerate(right_a) if rval == lval]
            if hits:
                for j in hits:
                    matched_r.add(j)
                    if not use_filter or sval == "k":
                        rows.append(lval)
            elif how == "full":
                if not use_filter or sval == "k":
                    rows.append(lval)
        if how == "full" and not use_filter:
            for j in range(len(right_a)):
                if j not in matched_r:
                    rows.append(None)
    else:
        matched_l = set()
        for rval in right_a:
            hits = [i for i, lval in enumerate(left_a) if lval == rval]
            if hits:
                for i in hits:
                    matched_l.add(i)
                    if not use_filter or left_s[i] == "k":
                        rows.append(left_a[i])
            elif how == "full" and not use_filter:
                rows.append(None)
        if how == "full":
            for i, (lval, sval) in enumerate(zip(left_a, left_s)):
                if i not in matched_l and (not use_filter or sval == "k"):
                    rows.append(lval)
    return rows


def expected(p):
    joined = _joined_left_keys(p)
    order = p["order"]
    if p["offset"] is None:
        return _sort_opt(joined) if order == "none" else joined
    start, end = _slice_bounds(len(joined), p["offset"], p["length"])
    out = joined[start:end]
    return _sort_opt(out) if order == "none" else out
