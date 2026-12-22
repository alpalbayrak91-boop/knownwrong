"""polars streaming engine: cross join + expr == expr filter leaks temp key columns and drops right payload."""


def cases():
    return [
        ("case2: select l_loc, r_loc", True,
         {"left": {"l_loc": ["L1"], "l_val": [1]}, "right": {"r_loc": ["L2"], "r_val": [2]},
          "group": ["L1", "L2"], "select": ["l_loc", "r_loc"], "pre_filter": False}),
        ("case3: select all four columns", True,
         {"left": {"l_loc": ["L1"], "l_val": [1]}, "right": {"r_loc": ["L2"], "r_val": [2]},
          "group": ["L1", "L2"], "select": ["l_loc", "r_loc", "l_val", "r_val"], "pre_filter": True}),
        ("two rows survive, select l_loc, r_loc", True,
         {"left": {"l_loc": ["L1", "L2"], "l_val": [1, 2]}, "right": {"r_loc": ["L2", "L1"], "r_val": [2, 3]},
          "group": ["L1", "L2"], "select": ["l_loc", "r_loc"], "pre_filter": False}),
        ("zero surviving rows: schema is correct", False,
         {"left": {"l_loc": ["L1"], "l_val": [3]}, "right": {"r_loc": ["L2"], "r_val": [2]},
          "group": ["L1", "L2"], "select": ["l_loc", "r_loc", "l_val", "r_val"], "pre_filter": True}),
        ("no equality filter at all", False,
         {"left": {"l_loc": ["L1"], "l_val": [1]}, "right": {"r_loc": ["L2"], "r_val": [2]},
          "group": ["L1", "L2"], "select": ["l_loc", "r_loc", "l_val", "r_val"], "pre_filter": True,
          "no_eq": True}),
        ("equality rewritten as (s & d) | (~s & ~d)", False,
         {"left": {"l_loc": ["L1"], "l_val": [1]}, "right": {"r_loc": ["L2"], "r_val": [2]},
          "group": ["L1", "L2"], "select": ["l_loc", "r_loc"], "pre_filter": True, "rewritten": True}),
        ("plain column equality l_loc == r_loc", False,
         {"left": {"l_loc": ["L1"], "l_val": [1]}, "right": {"r_loc": ["L1"], "r_val": [2]},
          "group": ["L1", "L2"], "select": ["l_loc", "r_loc", "l_val", "r_val"], "pre_filter": True,
          "plain_eq": True}),
    ]


def observed(p):
    import polars as pl

    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    group = p["group"]
    s = pl.col("l_loc").is_in(group)
    d = pl.col("r_loc").is_in(group)

    lf = left.join(right, how="cross")
    if p["pre_filter"]:
        lf = lf.filter(pl.col("l_val") <= pl.col("r_val"))
    if not p.get("no_eq"):
        if p.get("rewritten"):
            lf = lf.filter((s & d) | (~s & ~d))
        elif p.get("plain_eq"):
            lf = lf.filter(pl.col("l_loc") == pl.col("r_loc"))
        else:
            lf = lf.filter(s == d)
    lf = lf.select(p["select"])
    return lf.collect(engine="streaming").columns


def expected(p):
    # A cross join produces every pair of rows; the filters only remove rows, they never
    # change the schema. `select` therefore always yields exactly the requested columns,
    # in the requested order, regardless of how many rows survive.
    return list(p["select"])
