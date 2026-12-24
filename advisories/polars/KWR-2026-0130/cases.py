"""polars: join(maintain_order=...).head(n) followed by an order-insensitive step takes the wrong rows."""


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
    return sorted(vals, key=lambda v: (0, 0) if v is None else (1, v))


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
        ("left join, head(1) then sum, maintain_order=right_left", True,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "left",
          "maintain_order": "right_left", "slice": ["head", 1], "then": "sum"}),
        ("streaming left join, head(6) then sum, maintain_order=left_right", True,
         {"left": [3, 0, 4, 0, 2], "right": [4, 4, 1, 0, 0, 1], "w": [6, 9, 6, 16, 25, 4],
          "how": "left", "maintain_order": "left_right", "slice": ["head", 6], "then": "sum", "engine": "streaming"}),
        ("head(1) alone, maintain_order=left", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["head", 1], "then": "none"}),
        ("left join, head(1) then sort, maintain_order=left (preserves left naturally)", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "left",
          "maintain_order": "left", "slice": ["head", 1], "then": "sort"}),
        ("head(2) then sort, maintain_order=left (full window)", False,
         {"left": [1, 0], "right": [0, 1], "w": [1, 2], "how": "inner",
          "maintain_order": "left", "slice": ["head", 2], "then": "sort"}),
    ]


def observed(p):
    import polars as pl

    left = pl.LazyFrame({"k": p["left"]})
    right = pl.LazyFrame({"k": p["right"], "w": p["w"]})
    q = left.join(right, on="k", how=p.get("how", "inner"), maintain_order=p["maintain_order"])
    how_s, *args = p["slice"]
    if how_s == "slice":
        q = q.slice(args[0], args[1])
    else:
        q = getattr(q, how_s)(args[0])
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
    eng = p.get("engine", "in-memory")
    df = q.collect() if eng is None else q.collect(engine=eng)
    out = [None if v is None else int(v) for v in df["w"].to_list()]
    return _sort_opt(out) if then in ("unique", "group_by") else out


def _join_tuples(p):
    # Return full joined rows as tuples matching Polars column layout:
    # inner/left/right coalesces key 'k'; full (default coalesce=False) keeps (k_left, k_right, w).
    la = p["left"]
    ra, rw = p["right"], p["w"]
    how = p.get("how", "inner")
    mo = p["maintain_order"]
    rows = []
    if mo in ("left", "left_right"):
        matched_r = set()
        for lk in la:
            hits = [j for j, rk in enumerate(ra) if rk == lk]
            if hits:
                for j in hits:
                    matched_r.add(j)
                    if how == "full":
                        rows.append((lk, ra[j], rw[j]))
                    else:
                        rows.append((lk, rw[j]))
            elif how == "left":
                rows.append((lk, None))
            elif how == "full":
                rows.append((lk, None, None))
        if how == "right":
            for j, (rk, wv) in enumerate(zip(ra, rw)):
                if j not in matched_r:
                    rows.append((rk, wv))
        elif how == "full":
            for j, (rk, wv) in enumerate(zip(ra, rw)):
                if j not in matched_r:
                    rows.append((None, rk, wv))
    else:
        matched_l = set()
        for j, (rk, wv) in enumerate(zip(ra, rw)):
            hits = [i for i, lk in enumerate(la) if lk == rk]
            if hits:
                for i in hits:
                    matched_l.add(i)
                    if how == "full":
                        rows.append((la[i], rk, wv))
                    else:
                        rows.append((rk, wv))
            elif how == "right":
                rows.append((rk, wv))
            elif how == "full":
                rows.append((None, rk, wv))
        if how == "left":
            for i, lk in enumerate(la):
                if i not in matched_l:
                    rows.append((lk, None))
        elif how == "full":
            for i, lk in enumerate(la):
                if i not in matched_l:
                    rows.append((lk, None, None))
    return rows


def expected(p):
    rows = _join_tuples(p)
    how_s, *args = p["slice"]
    if how_s == "head":
        rows = rows[: args[0]]
    elif how_s == "tail":
        rows = rows[-args[0] :] if args[0] > 0 else []
    elif how_s == "slice":
        start, end = _slice_bounds(len(rows), args[0], args[1])
        rows = rows[start:end]

    w_vals = [r[-1] for r in rows]
    then = p["then"]
    if then == "sort":
        return _sort_opt(w_vals)
    if then == "sum":
        return [sum(v for v in w_vals if v is not None)]
    if then == "min":
        non_null = [v for v in w_vals if v is not None]
        return [min(non_null)] if non_null else [None]
    if then == "unique":
        seen = set()
        dedup_w = []
        for r in rows:
            if r not in seen:
                seen.add(r)
                dedup_w.append(r[-1])
        return _sort_opt(dedup_w)
    if then == "group_by":
        groups = {}
        for r in rows:
            k = r[0]
            groups[k] = groups.get(k, 0) + (0 if r[-1] is None else r[-1])
        return _sort_opt(list(groups.values()))
    if then == "count":
        return [len(rows)]
    return w_vals
