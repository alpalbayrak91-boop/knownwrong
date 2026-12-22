"""polars: coalescing full join on Int32 vs Int64 keys + unique() returns garbage rows."""


def cases():
    return [
        ("mixed integer keys, original repro", True,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int32", "rdtype": "Int64", "unique": True, "engine": None}),
        ("mixed integer keys, match is first left row", True,
         {"lk": [3, 4], "ls": ["e", "f"], "rk": [3], "rx": ["g"], "ry": ["h"],
          "ldtype": "Int32", "rdtype": "Int64", "unique": True, "engine": None}),
        ("mixed integer keys, larger key values", True,
         {"lk": [12, 11], "ls": ["i", "j"], "rk": [11], "rx": ["k"], "ry": ["l"],
          "ldtype": "Int32", "rdtype": "Int64", "unique": True, "engine": None}),
        # Near misses: change one part of the condition, retaining all three strings.
        ("same Int64 key dtype on both sides", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int64", "rdtype": "Int64", "unique": True, "engine": None}),
        ("no unique after the join", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int32", "rdtype": "Int64", "unique": False, "engine": None}),
        ("in-memory engine", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int32", "rdtype": "Int64", "unique": True, "engine": "in-memory"}),
    ]


def observed(p):
    import polars as pl

    dtypes = {"Int32": pl.Int32, "Int64": pl.Int64}
    left = pl.LazyFrame({
        "k": pl.Series(p["lk"], dtype=dtypes[p["ldtype"]]),
        "s": p["ls"],
    })
    right = pl.LazyFrame({
        "k": pl.Series(p["rk"], dtype=dtypes[p["rdtype"]]),
        "x": p["rx"],
        "y": p["ry"],
    })

    out = left.join(right, on="k", how="full", coalesce=True)
    if p["unique"]:
        out = out.unique()
    if p["engine"] is None:
        df = out.collect()
    else:
        df = out.collect(engine=p["engine"])

    # Row order is not part of join or unique semantics.
    return sorted([list(row) for row in df.rows()], key=repr)


def expected(p):
    # Documented rule: a full join keeps all rows from both sides, coalesce=True
    # merges the join keys, and unmatched non-key columns are null. unique()
    # then removes duplicate rows. Integer dtype does not change key equality.
    left = list(zip(p["lk"], p["ls"]))
    right = list(zip(p["rk"], p["rx"], p["ry"]))

    rows = []
    matched_right = set()
    for k, s in left:
        hits = [i for i, r in enumerate(right) if r[0] == k]
        if hits:
            for i in hits:
                matched_right.add(i)
                rows.append([k, s, right[i][1], right[i][2]])
        else:
            rows.append([k, s, None, None])

    for i, (k, x, y) in enumerate(right):
        if i not in matched_right:
            rows.append([k, None, x, y])

    if p["unique"]:
        seen = set()
        deduped = []
        for row in rows:
            marker = tuple(row)
            if marker not in seen:
                seen.add(marker)
                deduped.append(row)
        rows = deduped

    return sorted(rows, key=repr)
