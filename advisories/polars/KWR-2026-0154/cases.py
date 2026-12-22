"""polars SQL resolves both sides of a same-named joined column to the left table."""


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
        ("same-named numeric column, inner join", True,
         {"left": {"id": [1, 2], "value": [10, 20]},
          "right": {"id": [1, 2], "value": [100, 200]},
          "sql": "SELECT a.id, a.value AS lv, b.value AS rv FROM a JOIN b ON a.id = b.id"}),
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


def observed(p):
    import polars as pl
    ctx = pl.SQLContext()
    ctx.register("a", pl.DataFrame(p["left"]))
    ctx.register("b", pl.DataFrame(p["right"]))
    out = ctx.execute(p["sql"]).collect()
    return [list(row) for row in out.rows()]


def expected(p):
    # SQL table qualification means that "a.col" reads col from the left row and
    # "b.col" reads it from the right row. An inner join emits every pair whose
    # join keys are equal, after which the SELECT projection is applied.
    left, right = p["left"], p["right"]
    select_part = p["sql"].split("SELECT", 1)[1].split("FROM", 1)[0]
    items = [s.strip() for s in select_part.split(",")]

    right_by_id = {}
    for ri, key in enumerate(right["id"]):
        right_by_id.setdefault(key, []).append(ri)

    rows = []
    for li, key in enumerate(left["id"]):
        for ri in right_by_id.get(key, []):
            row = []
            for item in items:
                expr = item.split(" AS ")[0].strip()
                alias, col = expr.split(".")
                if alias == "a":
                    row.append(left[col][li])
                else:
                    row.append(right[col][ri])
            rows.append(row)
    return rows
