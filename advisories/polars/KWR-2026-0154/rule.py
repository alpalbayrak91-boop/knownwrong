import random


def sample(rng: random.Random):
    size = rng.choice([1, 2, 3, 4])
    ids_l = list(range(1, size + 1))
    ids_r = list(range(1, size + 1))
    join_type = rng.choice(["JOIN", "INNER JOIN", "LEFT JOIN", "CROSS JOIN"])
    if join_type == "LEFT JOIN" and rng.random() < 0.5:
        ids_r[-1] = size + 10
    elif join_type in ("JOIN", "INNER JOIN") and rng.random() < 0.15:
        ids_r = [size + 10 + i for i in range(size)]

    dtype = rng.choice(["str", "int"])
    shared = rng.choice([True, True, True, False])
    right_col = "data" if shared else "other"

    if dtype == "str":
        l_vals = [f"L{i}" for i in range(size)]
        r_vals = list(l_vals) if rng.random() < 0.15 else [f"R{i}" for i in range(size)]
    else:
        l_vals = [10 + i for i in range(size)]
        r_vals = list(l_vals) if rng.random() < 0.15 else [100 + i for i in range(size)]

    left = {"id": ids_l, "data": l_vals}
    right = {"id": ids_r, right_col: r_vals}

    proj = rng.choice(["both", "both", "right_only", "left_only", "right_id"])
    if proj == "both":
        sel = f"a.id, a.data AS d1, b.{right_col} AS d2"
    elif proj == "right_only":
        sel = f"a.id, b.{right_col} AS d2"
    elif proj == "right_id":
        sel = f"a.id AS lid, b.id AS rid, b.{right_col} AS d2"
    else:
        sel = "a.id, a.data AS d1"

    on = "" if join_type == "CROSS JOIN" else (" USING (id)" if (rng.random() < 0.3 and proj != "right_id") else " ON a.id = b.id")
    sql = f"SELECT {sel} FROM a {join_type} b{on}"
    return {"left": left, "right": right, "sql": sql}


def _right_shared_cols(p):
    sql = p["sql"]
    sel = sql.split("SELECT", 1)[1].split("FROM", 1)[0]
    cols = []
    for item in sel.split(","):
        expr = item.split(" AS ")[0].strip()
        if "." in expr:
            alias, col = expr.split(".", 1)
            if alias == "b" and col in p["left"] and col in p["right"]:
                cols.append(col)
    return cols


def applies(p):
    shared_cols = _right_shared_cols(p)
    if not shared_cols:
        return False
    left, right, sql = p["left"], p["right"], p["sql"]
    join_type = "CROSS" if "CROSS JOIN" in sql else ("LEFT" if "LEFT JOIN" in sql else "INNER")
    right_by_id = {}
    for ri, key in enumerate(right["id"]):
        right_by_id.setdefault(key, []).append(ri)

    for li, key in enumerate(left["id"]):
        if join_type == "CROSS":
            matches = list(range(len(right["id"])))
        else:
            matches = right_by_id.get(key, [])
            if not matches and join_type == "LEFT":
                matches = [None]
        for ri in matches:
            for col in shared_cols:
                rval = None if ri is None else right[col][ri]
                if left[col][li] != rval:
                    return True
    return False


def workaround(p):
    import polars as pl

    left, right, sql = p["left"], dict(p["right"]), p["sql"]
    shared_cols = set(_right_shared_cols(p))
    sel_part, rest = sql.split(" FROM ", 1)
    for col in sorted(shared_cols):
        new_name = f"{col}_r"
        if col == "id":
            right[new_name] = list(right["id"])
        else:
            right[new_name] = right.pop(col)
        sel_part = sel_part.replace(f"b.{col}", f"b.{new_name}")
    sql = f"{sel_part} FROM {rest}"
    ctx = pl.SQLContext()
    ctx.register("a", pl.DataFrame(left))
    ctx.register("b", pl.DataFrame(right))
    out = ctx.execute(sql).collect()
    return sorted(
        [list(row) for row in out.rows()],
        key=lambda r: tuple((v is None, str(v) if v is not None else "") for v in r),
    )
