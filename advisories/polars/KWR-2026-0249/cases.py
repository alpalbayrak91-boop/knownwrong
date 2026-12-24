"""polars: sort(k).unique(c, keep='first' or 'last') before an unordered op drops the first sort."""


def cases():
    return [
        ("issue example, keep=last", True,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "id", "keep": "last"}),
        ("issue example, keep=first", True,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "id", "keep": "first"}),
        ("two groups, keep=last", True,
         {"order": [5, 1, 4, 2], "id": ["A", "B", "A", "B"], "key": "order", "col": "id", "keep": "last"}),
        ("trailing unique(maintain_order=False)", True,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "id", "keep": "last",
          "tail": "unique_unordered"}),
        ("keep none is independent of input order", False,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "id", "keep": "none"}),
        ("no duplicate group keys", False,
         {"order": [3, 2, 1], "id": ["A", "B", "C"], "key": "order", "col": "id", "keep": "last"}),
        ("input is already sorted", False,
         {"order": [1, 2, 3], "id": ["B", "A", "A"], "key": "order", "col": "id", "keep": "last"}),
        ("unique on the sort key itself", False,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "order", "keep": "last"}),
    ]


def _sort_polars(rows, descending=False, tie_by_id=False):
    # Polars default nulls_last=False puts None first regardless of descending.
    nulls = [r for r in rows if r[0] is None]
    non_nulls = [r for r in rows if r[0] is not None]
    if tie_by_id:
        nulls = sorted(nulls, key=lambda r: r[1])
        non_nulls = sorted(non_nulls, key=lambda r: (-r[0] if descending else r[0], r[1]))
    else:
        non_nulls = sorted(non_nulls, key=lambda r: r[0], reverse=descending)
    return nulls + non_nulls


def observed(p):
    import polars as pl

    df = pl.DataFrame({"order": p["order"], "id": p["id"]})
    desc1 = p.get("desc1", False)
    desc2 = p.get("desc2", False)
    mo = p.get("mo", False)
    tail = p.get("tail", "sort")
    q = (df.lazy()
           .sort(p["key"], descending=desc1)
           .unique([p["col"]], keep=p.get("keep", "last"), maintain_order=mo))
    if tail == "sort":
        q = q.sort([p["key"], "id"], descending=[desc2, False])
    elif tail == "unique_unordered":
        q = q.unique([p["col"]], maintain_order=False)
    elif tail == "group_sum":
        return q.group_by("id").agg(pl.col("order").sum()).sort("id").collect().to_dict(as_series=False)
    out = q.collect()
    if tail in ("unique_unordered", "none"):
        out = out.sort([p["key"], "id"])
    return [out["order"].to_list(), out["id"].to_list()]


def expected(p):
    rows = list(zip(p["order"], p["id"]))
    desc1 = p.get("desc1", False)
    desc2 = p.get("desc2", False)
    rows = _sort_polars(rows, descending=desc1, tie_by_id=False)
    groups = [r[0] if p["col"] == "order" else r[1] for r in rows]
    keep = p.get("keep", "last")

    if keep == "none":
        counts = {}
        for g in groups:
            counts[g] = counts.get(g, 0) + 1
        kept = [r for r, g in zip(rows, groups) if counts[g] == 1]
    elif keep == "first":
        seen = set()
        kept = []
        for r, g in zip(rows, groups):
            if g not in seen:
                seen.add(g)
                kept.append(r)
    else:
        survivor = {}
        for r, g in zip(rows, groups):
            survivor[g] = r
        kept = list(survivor.values())

    tail = p.get("tail", "sort")
    if tail == "group_sum":
        sums = {}
        for o, i in kept:
            sums[i] = sums.get(i, 0) + (o or 0)
        ids_sorted = sorted(sums.keys())
        return {"id": ids_sorted, "order": [sums[i] for i in ids_sorted]}

    if tail in ("sort", "unique_unordered", "none"):
        kept = _sort_polars(kept, descending=(desc2 if tail == "sort" else False), tie_by_id=True)
    return [[r[0] for r in kept], [r[1] for r in kept]]
