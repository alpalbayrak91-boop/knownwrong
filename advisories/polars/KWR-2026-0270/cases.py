"""polars SQLContext GROUP BY on a computed expression repeats a group key label."""


def cases():
    return [
        ("ge 5, two groups", True, {"x": [3, 5, 7], "expr": "x >= 5"}),
        ("eq 5, two groups", True, {"x": [3, 5, 7], "expr": "x = 5"}),
        ("gt 4, two groups", True, {"x": [1, 2, 9, 10], "expr": "x > 4"}),
        ("lt 5, two groups", True, {"x": [1, 6, 7], "expr": "x < 5"}),
        ("ge 5, single false group", False, {"x": [1, 2, 3], "expr": "x >= 5"}),
        ("plain column key", False, {"x": [3, 5, 7], "expr": "x"}),
        (
            "computed projection without GROUP BY",
            False,
            {"x": [3, 5, 7], "expr": "x >= 5", "group_by": False},
        ),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"x": p["x"]})
    # Register the table through the public API that exists on every release:
    # SQLContext() with no arguments, then register().
    ctx = pl.SQLContext()
    ctx.register("t", df)
    if not p.get("group_by", True):
        out = ctx.execute(
            "SELECT (" + p["expr"] + ") AS k FROM t"
        ).collect()
        return [row[0] for row in out.iter_rows()]

    out = ctx.execute(
        "SELECT (" + p["expr"] + ") AS k, COUNT(*) AS n "
        "FROM t GROUP BY (" + p["expr"] + ")"
    ).collect()
    # Sort so comparison does not depend on the order in which groups are emitted.
    rows = sorted((row[0], int(row[1])) for row in out.iter_rows())
    return [[key, count] for key, count in rows]


def expected(p):
    # Evaluate the comparison directly on each input value.
    x = p["x"]
    expr = p["expr"]
    if expr == "x":
        keys = list(x)
    else:
        column, op, rhs = expr.split()
        rhs = int(rhs)
        ops = {
            ">=": lambda a, b: a >= b,
            ">": lambda a, b: a > b,
            "<": lambda a, b: a < b,
            "=": lambda a, b: a == b,
        }
        keys = [ops[op](value, rhs) for value in x]

    if not p.get("group_by", True):
        return keys

    # SQL GROUP BY gives one row per distinct key, with COUNT(*) equal to
    # the number of input rows having that key.
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return [[key, counts[key]] for key in sorted(counts)]
