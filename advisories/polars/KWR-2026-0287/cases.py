"""Polars SQL OVER (ORDER BY ...) miscomputes running COUNT, SUM, MIN, and MAX windows."""


def cases():
    return [
        ("COUNT(x) OVER (ORDER BY y DESC)", True,
         {"g": ["a", "a", "a", "a"], "x": [10, 20, 30, 40], "y": [1, 2, 3, 4],
          "func": "COUNT", "partition": False, "order": "DESC", "api": "ctx"}),
        ("COUNT(*) OVER (PARTITION BY g ORDER BY y ASC)", True,
         {"g": ["a", "a", "b", "b"], "x": [30, 10, 40, 20], "y": [2, 1, 2, 1],
          "func": "COUNT*", "partition": True, "order": "ASC", "api": "df_sql"}),
        ("SUM(x) OVER (ORDER BY y ASC) unsorted", True,
         {"g": ["a", "a", "a", "a"], "x": [30, 10, 40, 20], "y": [3, 1, 4, 2],
          "func": "SUM", "partition": False, "order": "ASC", "api": "lf_sql"}),
        ("MAX(x) OVER (PARTITION BY g ORDER BY y ASC)", True,
         {"g": ["a", "a", "b", "b"], "x": [30, 10, 40, 20], "y": [2, 1, 2, 1],
          "func": "MAX", "partition": True, "order": "ASC", "api": "pl_sql"}),
        ("SUM(x) OVER (PARTITION BY g) no ORDER BY", False,
         {"g": ["a", "a", "b", "b"], "x": [30, 10, 40, 20], "y": [2, 1, 2, 1],
          "func": "SUM", "partition": True, "order": None, "api": "ctx"}),
        ("MAX(x) OVER (PARTITION BY g) no ORDER BY", False,
         {"g": ["a", "a", "b", "b"], "x": [30, 10, 40, 20], "y": [2, 1, 2, 1],
          "func": "MAX", "partition": True, "order": None, "api": "df_sql"}),
        ("single row per partition with ORDER BY", False,
         {"g": ["a", "b", "c"], "x": [10, 20, 30], "y": [1, 2, 3],
          "func": "COUNT", "partition": True, "order": "ASC", "api": "ctx"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"], "y": p["y"]})
    parts = []
    if p["partition"]:
        parts.append("PARTITION BY g")
    if p["order"] is not None:
        parts.append("ORDER BY y " + p["order"])
    over = " ".join(parts)
    fn = "COUNT(*)" if p["func"] == "COUNT*" else f"{p['func']}(x)"
    api = p.get("api", "ctx")
    table = "self" if api in ("df_sql", "lf_sql") else "df"
    sql = f"SELECT {fn} OVER ({over}) AS w FROM {table}"
    if api == "df_sql":
        out = df.sql(sql)
    elif api == "lf_sql":
        out = df.lazy().sql(sql).collect()
    elif api == "pl_sql":
        out = pl.sql(sql).collect()
    else:
        ctx = pl.SQLContext()
        ctx.register("df", df)
        out = ctx.execute(sql).collect()
    return [int(v) for v in out["w"].to_list()]


def expected(p):
    g, x, y = p["g"], p["x"], p["y"]
    n = len(x)
    out = [0] * n
    groups = {}
    for i in range(n):
        key = g[i] if p["partition"] else None
        groups.setdefault(key, []).append(i)

    fn = p["func"]
    for idxs in groups.values():
        if p["order"] is None:
            vals = [x[i] for i in idxs]
            if fn in ("COUNT", "COUNT*"):
                agg = len(vals)
            elif fn == "SUM":
                agg = sum(vals)
            elif fn == "MIN":
                agg = min(vals)
            else:
                agg = max(vals)
            for i in idxs:
                out[i] = agg
        else:
            desc = p["order"] == "DESC"
            ordered = sorted(idxs, key=lambda i: y[i], reverse=desc)
            acc = None
            for step, i in enumerate(ordered, 1):
                if fn in ("COUNT", "COUNT*"):
                    acc = step
                elif fn == "SUM":
                    acc = x[i] if acc is None else acc + x[i]
                elif fn == "MIN":
                    acc = x[i] if acc is None else min(acc, x[i])
                else:
                    acc = x[i] if acc is None else max(acc, x[i])
                out[i] = acc
    return out
