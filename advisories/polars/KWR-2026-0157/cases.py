"""polars list.unique and arr.unique misread trailing true bits in sliced nullable Boolean rows."""


def cases():
    return [
        ("issue reproduction", True, {
            "container": "list", "dtype": "bool", "maintain_order": False,
            "rows": [
                [], [None], [None, None], [None, None, None],
                [None, None, None, False], [None, None, None, False, None],
                [None, None, None, False, None],
                [None, None, None, False, None, None, None],
                [None, None, None, False, None, None, None],
                [None, None, None, False, None, None, None, True, True],
            ],
        }),
        ("minimal two-row [None], [True]", True, {
            "container": "list", "dtype": "bool", "maintain_order": False,
            "rows": [[None], [True]],
        }),
        ("drops false and adds true: [None, False], [True]", True, {
            "container": "list", "dtype": "bool", "maintain_order": False,
            "rows": [[None, False], [True]],
        }),
        ("arr.unique two-row Boolean Array", True, {
            "container": "array", "dtype": "bool", "maintain_order": False,
            "rows": [[None, None], [False, True]],
        }),
        ("63 nulls then [True] (same 64-bit word)", True, {
            "container": "list", "dtype": "bool", "maintain_order": False,
            "rows": [[None] * 63, [True]],
        }),
        ("64 nulls then [True] (next 64-bit word)", False, {
            "container": "list", "dtype": "bool", "maintain_order": False,
            "rows": [[None] * 64, [True]],
        }),
        ("only false follows null row", False, {
            "container": "list", "dtype": "bool", "maintain_order": False,
            "rows": [[None], [False]],
        }),
        ("maintain_order=True", False, {
            "container": "list", "dtype": "bool", "maintain_order": True,
            "rows": [[None], [True]],
        }),
        ("single null-only boolean row", False, {
            "container": "list", "dtype": "bool", "maintain_order": False,
            "rows": [[None]],
        }),
        ("integer list with null row then 1", False, {
            "container": "list", "dtype": "int", "maintain_order": False,
            "rows": [[None], [1]],
        }),
    ]


def observed(p):
    import polars as pl

    inner = pl.Boolean if p["dtype"] == "bool" else pl.Int64
    if p["container"] == "array":
        width = len(p["rows"][0])
        df = pl.DataFrame({"list_col": p["rows"]}, schema={"list_col": pl.Array(inner, width)})
        out = df.with_columns(pl.col("list_col").arr.unique(maintain_order=p["maintain_order"]).alias("set_col"))
    else:
        df = pl.DataFrame({"list_col": p["rows"]}, schema={"list_col": pl.List(inner)})
        out = df.with_columns(pl.col("list_col").list.unique(maintain_order=p["maintain_order"]).alias("set_col"))
    return out["set_col"].to_list()


def expected(p):
    result = []
    for row in p["rows"]:
        seen = set(row)
        ordered = [None] if None in seen else []
        ordered.extend(sorted(v for v in seen if v is not None))
        result.append(ordered)
    return result


def same(a, b):
    # Element order is unspecified when maintain_order=False; compare each row as a multiset.
    def norm(rows):
        return [sorted(("null",) if v is None else ("value", v) for v in row) for row in rows]
    return norm(a) == norm(b)
