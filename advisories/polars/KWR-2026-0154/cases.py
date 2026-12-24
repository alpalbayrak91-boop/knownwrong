"""polars SQL resolves right-side references to a same-named joined column to the left table."""


def cases():
    return [
        ("same-named data column, inner join", True,
         {"left": {"id": [1], "data": ["open"]},
          "right": {"id": [1], "data": ["closed"]},
          "sql": "SELECT a.id, a.data AS d1, b.data AS d2 FROM a JOIN b ON a.id = b.id"}),
        ("same-named data column, two rows", True,
         {"left": {"id": [1, 2], "data": ["open", "open"]},
          "right": {"id": [1, 2], "data": ["closed", "shut"]},
          "sql": "SELECT a.id, a.data AS d1, b.data AS d2 FROM a JOIN b ON a.id = b.id"}),
        ("same-named column, left join with unmatched row", True,
         {"left": {"id": [1, 3], "data": ["open", "pending"]},
          "right": {"id": [1, 2], "data": ["closed", "shut"]},
          "sql": "SELECT a.id, a.data AS d1, b.data AS d2 FROM a LEFT JOIN b ON a.id = b.id"}),
        ("only right-side same-named column projected", True,
         {"left": {"id": [1, 2], "data": ["open", "pending"]},
          "right": {"id": [1, 2], "data": ["closed", "shut"]},
          "sql": "SELECT a.id, b.data AS d2 FROM a JOIN b ON a.id = b.id"}),
        ("distinct payload column names", False,
         {"left": {"id": [1], "data": ["open"]},
          "right": {"id": [1], "other": ["closed"]},
          "sql": "SELECT a.id, a.data AS d1, b.other AS d2 FROM a JOIN b ON a.id = b.id"}),
        ("same-named column projected only from the left", False,
         {"left": {"id": [1], "data": ["open"]},
          "right": {"id": [1], "data": ["closed"]},
          "sql": "SELECT a.id, a.data AS d1 FROM a JOIN b ON a.id = b.id"}),
        ("shared name present but right projection uses another column", False,
         {"left": {"id": [1, 2], "data": ["open", "pending"]},
          "right": {"id": [1, 2], "data": ["closed", "shut"], "note": [10, 20]},
          "sql": "SELECT a.id, a.data AS d1, b.note AS d2 FROM a JOIN b ON a.id = b.id"}),
    ]


def _sort_key(row):
    return tuple((v is None, str(v) if v is not None else "") for v in row)


def observed(p):
    import polars as pl
    ctx = pl.SQLContext()
    ctx.register("a", pl.DataFrame(p["left"]))
    ctx.register("b", pl.DataFrame(p["right"]))
    out = ctx.execute(p["sql"]).collect()
    return sorted([list(row) for row in out.rows()], key=_sort_key)


def expected(p):
    # SQL table qualification means "a.col" reads col from the left row and
    # "b.col" reads it from the right row. Output rows are sorted because SQL
    # joins without ORDER BY have no guaranteed row order (Polars 2.2.0 can
    # emit hash-join rows in nondeterministic order).
    left, right = p["left"], p["right"]
    sql = p["sql"]
    select_part = sql.split("SELECT", 1)[1].split("FROM", 1)[0]
    items = [s.strip() for s in select_part.split(",")]
    join_type = "CROSS" if "CROSS JOIN" in sql else ("LEFT" if "LEFT JOIN" in sql else "INNER")

    right_by_id = {}
    for ri, key in enumerate(right["id"]):
        right_by_id.setdefault(key, []).append(ri)

    rows = []
    for li, key in enumerate(left["id"]):
        if join_type == "CROSS":
            matches = list(range(len(right["id"])))
        else:
            matches = right_by_id.get(key, [])
            if not matches and join_type == "LEFT":
                matches = [None]
        for ri in matches:
            row = []
            for item in items:
                expr = item.split(" AS ")[0].strip()
                alias, col = expr.split(".")
                if alias == "a":
                    row.append(left[col][li])
                else:
                    row.append(None if ri is None else right[col][ri])
            rows.append(row)
    return sorted(rows, key=_sort_key)
