"""A lazy join confuses a suffixed right column with the right join key of the same name."""


def _sort_key(row):
    return tuple((0, 0, "") if v is None else (1, 0, v) if isinstance(v, (int, float)) else (2, 0, str(v)) for v in row)


def cases():
    left = {"id": [1, 2, 3], "name": ["ann", "bob", "cy"]}
    colliding = {"id": [7, 8, 9], "id_right": [1, 2, 7], "score": [5, 6, 0]}
    plain = {"id": [7, 8, 9], "key": [1, 2, 7], "score": [5, 6, 0]}
    custom_right = {"id": [7, 8, 9], "id_r": [1, 2, 7], "score": [5, 6, 0]}

    def payload(right, right_on, op, how="inner", suffix="_right", engine="in-memory", coalesce=None, target=None, value=7):
        return {
            "left": left,
            "right": right,
            "left_on": "id",
            "right_on": right_on,
            "how": how,
            "suffix": suffix,
            "coalesce": coalesce,
            "engine": engine,
            "target": target if target is not None else "id" + suffix,
            "value": value,
            "op": op,
        }

    return [
        ("collect, suffixed id collides with right key", True,
         payload(colliding, "id_right", "collect")),
        ("select, suffixed id collides with right key", True,
         payload(colliding, "id_right", "select")),
        ("filter, suffixed id collides with right key", True,
         payload(colliding, "id_right", "filter")),
        ("left join, collect, suffixed id collides", True,
         payload(colliding, "id_right", "collect", how="left")),
        ("streaming, collect, suffixed id collides", True,
         payload(colliding, "id_right", "collect", engine="streaming")),
        ("custom suffix _r, filter, collides", True,
         payload(custom_right, "id_r", "filter", suffix="_r")),
        ("full join coalesce=True, collect, collides", True,
         payload(colliding, "id_right", "collect", how="full", coalesce=True)),
        ("filter non-colliding score column still drops colliding column", True,
         payload(colliding, "id_right", "filter", target="score", value=5)),
        ("collect, suffixed name differs from right key", False,
         payload(plain, "key", "collect")),
        ("select, suffixed name differs from right key", False,
         payload(plain, "key", "select")),
        ("filter, suffixed name differs from right key", False,
         payload(plain, "key", "filter")),
        ("select non-colliding score column", False,
         payload(colliding, "id_right", "select", target="score")),
        ("full join coalesce=True, filter on colliding column", False,
         payload(colliding, "id_right", "filter", how="full", coalesce=True)),
    ]


def expected(p):
    left, right = p["left"], p["right"]
    lk, rk = p["left_on"], p["right_on"]
    how = p.get("how", "inner")
    suffix = p.get("suffix", "_right")
    right_values = [c for c in right if c != rk]
    names = list(left) + [c + suffix if c in left else c for c in right_values]

    n_left = len(left[lk])
    n_right = len(right[rk])
    rows = []
    matched_right = set()
    for i in range(n_left):
        lkey = left[lk][i]
        found = False
        for j in range(n_right):
            if lkey == right[rk][j]:
                found = True
                matched_right.add(j)
                rows.append([left[c][i] for c in left] + [right[c][j] for c in right_values])
        if not found and how in ("left", "full"):
            rows.append([left[c][i] for c in left] + [None for _ in right_values])

    if how == "full":
        for j in range(n_right):
            if j not in matched_right:
                left_part = [right[rk][j] if c == lk else None for c in left]
                rows.append(left_part + [right[c][j] for c in right_values])

    target = names.index(p["target"])
    if p["op"] in ("select", "select_unused"):
        rows = [[row[target]] for row in rows]
    elif p["op"] == "filter":
        rows = [row for row in rows if row[target] == p["value"]]
    return sorted(rows, key=_sort_key)


def _run(p, optimizations=None):
    import polars as pl

    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    kwargs = {
        "left_on": p["left_on"],
        "right_on": p["right_on"],
        "how": p.get("how", "inner"),
        "suffix": p.get("suffix", "_right"),
    }
    if p.get("coalesce") is not None:
        kwargs["coalesce"] = p["coalesce"]
    query = left.join(right, **kwargs)
    if p["op"] in ("select", "select_unused"):
        query = query.select(p["target"])
    elif p["op"] == "filter":
        query = query.filter(pl.col(p["target"]) == p["value"])
    opts = optimizations if optimizations is not None else pl.QueryOptFlags()
    frame = query.collect(engine=p.get("engine", "in-memory"), optimizations=opts)
    return sorted([list(row) for row in frame.rows()], key=_sort_key)


def observed(p):
    return _run(p)
