"""polars: optimized slice/head/tail after a LazyFrame.join with maintain_order drops or reorders rows."""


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


def cases():
    L = {"a": [1, 0, 1, 0], "v": [10, 20, 30, 40]}
    R = {"a": [0, 1, 0], "jx": [9, 8, 7]}
    return [
        ("full join, left_right, head 3", True,
         {"left": L, "right": R, "how": "full", "maintain_order": "left_right", "n": 3}),
        ("full join, left, head 3", True,
         {"left": L, "right": R, "how": "full", "maintain_order": "left", "n": 3}),
        ("full join, left_right, tail 3", True,
         {"left": L, "right": R, "how": "full", "maintain_order": "left_right", "op": "tail", "n": 3}),
        ("left join, right_left, head 3", True,
         {"left": L, "right": R, "how": "left", "maintain_order": "right_left", "n": 3}),
        ("right join, left_right, slice(0, 1)", True,
         {"left": {"a": [2, 1, 0], "v": [10, 20, 30]}, "right": {"a": [0, 1, 9], "jx": [9, 8, 7]}, "how": "right", "maintain_order": "left_right", "op": "slice", "offset": 0, "n": 1}),
        ("inner join, right_left, head 3", True,
         {"left": L, "right": R, "how": "inner", "maintain_order": "right_left", "n": 3}),
        ("left join, left_right, head 3 (unaffected order)", False,
         {"left": L, "right": R, "how": "left", "maintain_order": "left_right", "n": 3}),
        ("right join, right_left, head 3 (unaffected order)", False,
         {"left": L, "right": R, "how": "right", "maintain_order": "right_left", "n": 3}),
        ("inner join, left_right, head 3 on streaming engine", False,
         {"left": L, "right": R, "how": "inner", "maintain_order": "left_right", "n": 3, "engine": "streaming"}),
        ("full join, head covers full output", False,
         {"left": L, "right": R, "how": "full", "maintain_order": "left_right", "n": 6}),
        ("full join, left_right, head 3, optimizations=none", False,
         {"left": L, "right": R, "how": "full", "maintain_order": "left_right", "n": 3, "opt_none": True}),
    ]


def observed(p):
    import polars as pl
    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    q = left.join(
        right, on="a", how=p["how"], maintain_order=p.get("maintain_order", "left_right")
    )
    op = p.get("op", "head")
    if op == "head":
        q = q.head(p["n"])
    elif op == "tail":
        q = q.tail(p["n"])
    else:
        q = q.slice(p.get("offset", 0), p["n"])
    kw = {}
    if p.get("engine") is not None:
        kw["engine"] = p["engine"]
    if p.get("opt_none"):
        kw["optimizations"] = pl.QueryOptFlags(slice_pushdown=False)
    df = q.collect(**kw)
    return [df["v"].to_list(), df["jx"].to_list()]


def _join_rows(p):
    la, lv = p["left"]["a"], p["left"]["v"]
    ra, rj = p["right"]["a"], p["right"]["jx"]
    how = p["how"]
    mo = p.get("maintain_order", "left_right")
    rows = []
    if mo in ("left", "left_right"):
        matched_right = set()
        for i, key in enumerate(la):
            hits = [j for j, rk in enumerate(ra) if rk == key]
            if hits:
                for j in hits:
                    rows.append((lv[i], rj[j]))
                    matched_right.add(j)
            elif how in ("full", "left"):
                rows.append((lv[i], None))
        if how in ("full", "right"):
            for j in range(len(ra)):
                if j not in matched_right:
                    rows.append((None, rj[j]))
    else:
        matched_left = set()
        for j, rkey in enumerate(ra):
            hits = [i for i, lk in enumerate(la) if lk == rkey]
            if hits:
                for i in hits:
                    rows.append((lv[i], rj[j]))
                    matched_left.add(i)
            elif how in ("full", "right"):
                rows.append((None, rj[j]))
        if how in ("full", "left"):
            for i in range(len(la)):
                if i not in matched_left:
                    rows.append((lv[i], None))
    return rows


def expected(p):
    rows = _join_rows(p)
    op = p.get("op", "head")
    if op == "head":
        rows = rows[: p["n"]]
    elif op == "tail":
        rows = rows[-p["n"] :] if p["n"] > 0 else []
    else:
        start, end = _slice_bounds(len(rows), p.get("offset", 0), p["n"])
        rows = rows[start:end]
    return [[r[0] for r in rows], [r[1] for r in rows]]
