"""polars: coalescing full join with upcast left key + unique() returns corrupted rows."""


def cases():
    return [
        ("Int32 vs Int64 keys, original repro", True,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int32", "rdtype": "Int64", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("Int16 vs Int64 keys", True,
         {"lk": [3, 4], "ls": ["e", "f"], "rk": [3], "rx": ["g"], "ry": ["h"],
          "ldtype": "Int16", "rdtype": "Int64", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("Float32 vs Float64 keys", True,
         {"lk": [2.0, 1.0], "ls": ["i", "j"], "rk": [1.0], "rx": ["k"], "ry": ["l"],
          "ldtype": "Float32", "rdtype": "Float64", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("UInt32 vs UInt64 keys", True,
         {"lk": [12, 11], "ls": ["m", "n"], "rk": [11], "rx": ["o"], "ry": ["p"],
          "ldtype": "UInt32", "rdtype": "UInt64", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("UInt32 left vs Int16 right (upcast to Int64)", True,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "UInt32", "rdtype": "Int16", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("UInt64 left vs Int32 right (upcast to Int128)", True,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "UInt64", "rdtype": "Int32", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("same Int64 key dtype on both sides", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int64", "rdtype": "Int64", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("swapped Int64 left vs Int32 right", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int64", "rdtype": "Int32", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("Int64 left vs UInt32 right (left already Int64)", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int64", "rdtype": "UInt32", "how": "full", "coalesce": True,
          "unique": True, "engine": None}),
        ("coalesce=False", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int32", "rdtype": "Int64", "how": "full", "coalesce": False,
          "unique": True, "engine": None}),
        ("no unique after the join", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int32", "rdtype": "Int64", "how": "full", "coalesce": True,
          "unique": False, "engine": None}),
        ("in-memory engine", False,
         {"lk": [2, 1], "ls": ["a", "b"], "rk": [1], "rx": ["c"], "ry": ["d"],
          "ldtype": "Int32", "rdtype": "Int64", "how": "full", "coalesce": True,
          "unique": True, "engine": "in-memory"}),
    ]


def observed(p):
    import polars as pl

    dtypes = {
        "Int16": pl.Int16, "Int32": pl.Int32, "Int64": pl.Int64,
        "UInt32": pl.UInt32, "UInt64": pl.UInt64,
        "Float32": pl.Float32, "Float64": pl.Float64,
    }
    left = pl.LazyFrame({
        "k": pl.Series(p["lk"], dtype=dtypes[p["ldtype"]]),
        "s": p["ls"],
    })
    right = pl.LazyFrame({
        "k": pl.Series(p["rk"], dtype=dtypes[p["rdtype"]]),
        "x": p["rx"],
        "y": p["ry"],
    })

    out = left.join(
        right,
        on="k",
        how=p.get("how", "full"),
        coalesce=p.get("coalesce", True),
    )
    if p["unique"]:
        out = out.unique()
    if p["engine"] is None:
        df = out.collect()
    else:
        df = out.collect(engine=p["engine"])

    return sorted([list(row) for row in df.rows()], key=repr)


def expected(p):
    how = p.get("how", "full")
    coalesce = p.get("coalesce", True)
    left = list(zip(p["lk"], p["ls"]))
    right = list(zip(p["rk"], p["rx"], p["ry"]))

    rows = []
    matched_right = set()
    for k, s in left:
        hits = [i for i, r in enumerate(right) if r[0] == k]
        if hits:
            for i in hits:
                matched_right.add(i)
                rk, rx, ry = right[i]
                if coalesce:
                    if how == "right":
                        rows.append([s, rk, rx, ry])
                    else:
                        rows.append([k, s, rx, ry])
                else:
                    rows.append([k, s, rk, rx, ry])
        elif how in ("full", "left"):
            if coalesce:
                rows.append([k, s, None, None])
            else:
                rows.append([k, s, None, None, None])

    if how in ("full", "right"):
        for i, (rk, rx, ry) in enumerate(right):
            if i not in matched_right:
                if coalesce:
                    if how == "right":
                        rows.append([None, rk, rx, ry])
                    else:
                        rows.append([rk, None, rx, ry])
                else:
                    rows.append([None, None, rk, rx, ry])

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
