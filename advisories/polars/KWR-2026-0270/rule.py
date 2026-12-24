import random


def sample(rng: random.Random):
    api = rng.choice(["ctx", "df_sql", "lf_sql", "pl_sql"])
    expr = rng.choice(["x >= 5", "x > 4", "x < 5", "x = 5", "x * 10", "x + 1", "x % 2", "x"])
    alias = rng.choice(["k", "k", "x", None])
    gb_choices = ["expr", "expr", "ordinal", "none"]
    if alias not in (None, "x"):
        gb_choices.append("alias")
    group_by = rng.choice(gb_choices)
    # Keep values non-negative so SQL % matches Python %
    pool = [0, 1, 2, 3, 5, 7, 9, 10]
    x = [rng.choice(pool) for _ in range(rng.randint(1, 6))]
    return {"x": x, "expr": expr, "alias": alias, "group_by": group_by, "api": api}


def applies(p):
    return (
        p["group_by"] == "expr"
        and p["expr"] not in ("x", "x % 2")
        and p["alias"] not in (None, "x")
    )


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"x": p["x"]})
    expr = p["expr"]
    alias = p["alias"]
    table = "self" if p["api"] in ("df_sql", "lf_sql") else "t"
    proj = f"({expr}) AS {alias}" if alias else f"({expr})"
    # Group by alias when present, otherwise ordinal 1
    key = alias if alias else "1"
    sql = f"SELECT {proj}, COUNT(*) AS n FROM {table} GROUP BY {key}"
    if p["api"] == "df_sql":
        out = df.sql(sql)
    elif p["api"] == "lf_sql":
        out = df.lazy().sql(sql).collect()
    elif p["api"] == "pl_sql":
        t = df
        out = pl.sql(sql).collect()
    else:
        ctx = pl.SQLContext()
        ctx.register("t", df)
        out = ctx.execute(sql).collect()
    rows = sorted((row[0], int(row[1])) for row in out.iter_rows())
    return [[k, c] for k, c in rows]
