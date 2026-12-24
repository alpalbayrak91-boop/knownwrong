import random


def sample(rng: random.Random):
    size = rng.choice([1, 2, 3, 4])
    ids_l = list(range(1, size + 1))
    ids_r = list(range(1, size + 1))
    join_type = rng.choice(["JOIN", "INNER JOIN", "LEFT JOIN", "CROSS JOIN"])
    if join_type == "LEFT JOIN" and rng.random() < 0.5:
        ids_r[-1] = size + 10

    dtype = rng.choice(["str", "int"])
    shared = rng.choice([True, True, True, False])
    right_col = "data" if shared else "other"

    if dtype == "str":
        l_vals = [f"L{i}" for i in range(size)]
        r_vals = [f"R{i}" for i in range(size)]
    else:
        l_vals = [10 + i for i in range(size)]
        r_vals = [100 + i for i in range(size)]

    left = {"id": ids_l, "data": l_vals}
    right = {"id": ids_r, right_col: r_vals}

    proj = rng.choice(["both", "both", "right_only", "left_only"])
    if proj == "both":
        sel = f"a.id, a.data AS d1, b.{right_col} AS d2"
    elif proj == "right_only":
        sel = f"a.id, b.{right_col} AS d2"
    else:
        sel = "a.id, a.data AS d1"

    on = "" if join_type == "CROSS JOIN" else (" USING (id)" if rng.random() < 0.3 else " ON a.id = b.id")
    sql = f"SELECT {sel} FROM a {join_type} b{on}"
    return {"left": left, "right": right, "sql": sql}


def applies(p):
    sql = p["sql"]
    sel = sql.split("SELECT", 1)[1].split("FROM", 1)[0]
    if "b.data" not in sel:
        return False
    return "data" in p["left"] and "data" in p["right"]


def workaround(p):
    import polars as pl

    left, right, sql = p["left"], dict(p["right"]), p["sql"]
    if "data" in left and "data" in right and "b.data" in sql:
        right["data_r"] = right.pop("data")
        sql = sql.replace("b.data", "b.data_r")
    ctx = pl.SQLContext()
    ctx.register("a", pl.DataFrame(left))
    ctx.register("b", pl.DataFrame(right))
    out = ctx.execute(sql).collect()
    return sorted([list(row) for row in out.rows()], key=lambda r: tuple((v is None, str(v) if v is not None else "") for v in r))
