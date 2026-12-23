"""polars: sort(k).unique(c, keep="last").sort(k) can drop the first sort."""


def cases():
    return [
        ("issue example", True,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "id"}),
        ("two groups, keep last", True,
         {"order": [5, 1, 4, 2], "id": ["A", "B", "A", "B"], "key": "order", "col": "id"}),
        ("three groups", True,
         {"order": [9, 3, 7, 1, 5], "id": ["X", "Y", "X", "Z", "Y"],
          "key": "order", "col": "id"}),
        ("keep none is independent of input order", False,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "id",
          "keep": "none"}),
        ("no duplicate group keys", False,
         {"order": [3, 2, 1], "id": ["A", "B", "C"], "key": "order", "col": "id"}),
        ("input is already sorted", False,
         {"order": [1, 2, 3], "id": ["B", "A", "A"], "key": "order", "col": "id"}),
        ("unique on the sort key itself", False,
         {"order": [3, 2, 1], "id": ["A", "A", "B"], "key": "order", "col": "order"}),
    ]


def observed(p):
    import polars as pl

    # Build the frame from a dict of lists via the public DataFrame constructor
    # (LazyFrame(dict) is not accepted by very old releases).
    df = pl.DataFrame({"order": p["order"], "id": p["id"]})
    out = (df.lazy()
             .sort(p["key"])
             .unique([p["col"]], keep=p.get("keep", "last"))
             .sort(p["key"])
             .collect())
    return [out["order"].to_list(), out["id"].to_list()]


def expected(p):
    # Polars documents keep="last" as "Keep the last row"; keep="none" drops
    # every row belonging to a duplicated group. After the initial ascending
    # sort, the last row of an id group is the one with the largest order.
    # The final sort only rearranges the surviving rows.
    rows = sorted(zip(p["order"], p["id"]), key=lambda r: r[0])
    groups = [r[0] if p["col"] == "order" else r[1] for r in rows]

    if p.get("keep", "last") == "none":
        counts = {g: groups.count(g) for g in groups}
        kept = [r for r, g in zip(rows, groups) if counts[g] == 1]
    else:
        survivor = {}
        for r, g in zip(rows, groups):
            survivor[g] = r
        kept = list(survivor.values())

    kept = sorted(kept, key=lambda r: r[0])
    return [[r[0] for r in kept], [r[1] for r in kept]]
