"""Polars SQL re-evaluates aliased computed GROUP BY expressions on the aggregated key."""


def cases():
    return [
        ("ge 5, two groups", True, {"x": [3, 5, 7], "expr": "x >= 5", "alias": "k", "group_by": "expr", "api": "ctx"}),
        ("eq 5, two groups", True, {"x": [3, 5, 7], "expr": "x = 5", "alias": "k", "group_by": "expr", "api": "df_sql"}),
        ("arith x * 10", True, {"x": [3, 5, 7], "expr": "x * 10", "alias": "k", "group_by": "expr", "api": "lf_sql"}),
        ("arith x + 1 via pl.sql", True, {"x": [1, 6, 7], "expr": "x + 1", "alias": "k", "group_by": "expr", "api": "pl_sql"}),
        ("group by alias", False, {"x": [3, 5, 7], "expr": "x >= 5", "alias": "k", "group_by": "alias", "api": "ctx"}),
        ("unaliased computed key", False, {"x": [3, 5, 7], "expr": "x * 10", "alias": None, "group_by": "expr", "api": "ctx"}),
        ("plain column key", False, {"x": [3, 5, 7], "expr": "x", "alias": "k", "group_by": "expr", "api": "ctx"}),
        ("computed projection without GROUP BY", False, {"x": [3, 5, 7], "expr": "x >= 5", "alias": "k", "group_by": "none", "api": "ctx"}),
    ]


def _sql(p, group_by=None):
    expr = p["expr"]
    alias = p.get("alias", "k")
    gb = p.get("group_by", "expr") if group_by is None else group_by
    if isinstance(gb, bool):
        gb = "expr" if gb else "none"
    table = "self" if p.get("api", "ctx") in ("df_sql", "lf_sql") else "t"
    proj = f"({expr}) AS {alias}" if alias else f"({expr})"
    if gb == "none":
        return f"SELECT {proj} FROM {table}"
    if gb == "alias":
        key = alias
    elif gb == "ordinal":
        key = "1"
    else:
        key = f"({expr})"
    return f"SELECT {proj}, COUNT(*) AS n FROM {table} GROUP BY {key}"


def _run_sql(p, sql):
    import polars as pl

    df = pl.DataFrame({"x": p["x"]})
    api = p.get("api", "ctx")
    if api == "df_sql":
        out = df.sql(sql)
    elif api == "lf_sql":
        out = df.lazy().sql(sql).collect()
    elif api == "pl_sql":
        t = df
        out = pl.sql(sql).collect()
    else:
        ctx = pl.SQLContext()
        ctx.register("t", df)
        out = ctx.execute(sql).collect()
    gb = p.get("group_by", "expr")
    if gb is False or gb == "none":
        return [row[0] for row in out.iter_rows()]
    rows = sorted((row[0], int(row[1])) for row in out.iter_rows())
    return [[key, count] for key, count in rows]


def observed(p):
    return _run_sql(p, _sql(p))


def expected(p):
    x = p["x"]
    expr = p["expr"]
    if expr == "x":
        keys = list(x)
    else:
        _, op, rhs = expr.split()
        rhs = int(rhs)
        ops = {
            ">=": lambda a, b: a >= b,
            ">": lambda a, b: a > b,
            "<": lambda a, b: a < b,
            "=": lambda a, b: a == b,
            "*": lambda a, b: a * b,
            "+": lambda a, b: a + b,
            "%": lambda a, b: a % b,
        }
        keys = [ops[op](value, rhs) for value in x]

    gb = p.get("group_by", "expr")
    if gb is False or gb == "none":
        return keys

    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return [[key, counts[key]] for key in sorted(counts)]
