"""polars: replace_strict()/replace() with Series lookups or lit(Series).implode() inside over()/group_by().agg()."""


def cases():
    return [
        ("replace_strict(Series, Series).over('cat')", True,
         {"mode": "replace_strict_over", "lookup_kind": "series", "cat": ["a", "b", "a", "a", "b"],
          "keys": ["a", "b", "c"], "vals": [102, 100, 101], "default": -1}),
        ("replace(Series, Series).over('cat')", True,
         {"mode": "replace_over", "lookup_kind": "series", "cat": ["a", "b", "a", "b"],
          "keys": ["a", "b"], "vals": ["x", "y"], "default": None}),
        ("group_by().agg(replace_strict(Series, Series))", True,
         {"mode": "replace_strict_groupby", "lookup_kind": "series", "cat": ["a", "b"],
          "keys": ["a", "b"], "vals": [1, 2], "default": -1}),
        ("group_by().agg(lit(Series).implode())", True,
         {"mode": "implode_groupby", "lookup_kind": "series", "cat": ["a"],
          "keys": [3], "vals": [1], "default": None}),
        ("replace_strict(list, list).over('cat')", False,
         {"mode": "replace_strict_over", "lookup_kind": "list", "cat": ["a", "b", "a", "b"],
          "keys": ["a", "b"], "vals": [10, 20], "default": -1}),
        ("replace_strict(dict).over('cat')", False,
         {"mode": "replace_strict_over", "lookup_kind": "dict", "cat": ["a", "b", "a", "b"],
          "keys": ["a", "b"], "vals": [10, 20], "default": -1}),
        ("replace_strict(Series, Series) without over()", False,
         {"mode": "replace_strict_plain", "lookup_kind": "series", "cat": ["a", "b", "a", "b"],
          "keys": ["a", "b"], "vals": [10, 20], "default": -1}),
        ("replace_strict(Series, Series).over('cat'), only first key present", False,
         {"mode": "replace_strict_over", "lookup_kind": "series", "cat": ["a", "a", "a"],
          "keys": ["a", "b"], "vals": [7, 8], "default": -1}),
    ]


def observed(p):
    import polars as pl

    mode = p["mode"]
    kind = p["lookup_kind"]
    if mode == "implode_groupby":
        df = pl.DataFrame({"g": [1] * len(p["keys"]), "a": p["keys"]})
        out = df.group_by("g").agg(x=pl.col("a").implode().list.concat(pl.lit(pl.Series(p["vals"])).implode()))
        return out["x"].to_list()

    df = pl.DataFrame({"cat": p["cat"]})
    if kind == "series":
        old, new = pl.Series("k", p["keys"]), pl.Series("v", p["vals"])
    elif kind == "list":
        old, new = p["keys"], p["vals"]
    else:
        old, new = dict(zip(p["keys"], p["vals"])), None

    if mode == "replace_over":
        expr = (pl.col("cat").replace(old) if kind == "dict" else pl.col("cat").replace(old, new)).over("cat")
        return df.select(expr.alias("out"))["out"].to_list()
    if mode == "replace_strict_groupby":
        expr = (pl.col("cat").replace_strict(old, default=p["default"]) if kind == "dict"
                else pl.col("cat").replace_strict(old, new, default=p["default"]))
        return df.group_by("cat", maintain_order=True).agg(expr.alias("out")).sort("cat")["out"].to_list()
    expr = (pl.col("cat").replace_strict(old, default=p["default"]) if kind == "dict"
            else pl.col("cat").replace_strict(old, new, default=p["default"]))
    if mode == "replace_strict_over":
        expr = expr.over("cat")
    return df.select(expr.alias("out"))["out"].to_list()


def expected(p):
    mode = p["mode"]
    if mode == "implode_groupby":
        return [list(p["keys"]) + list(p["vals"])]
    mapping = dict(zip(p["keys"], p["vals"]))
    if mode == "replace_over":
        return [mapping.get(c, c) for c in p["cat"]]
    if mode == "replace_strict_groupby":
        groups = {}
        for c in p["cat"]:
            groups.setdefault(c, []).append(mapping.get(c, p["default"]))
        return [groups[c] for c in sorted(groups)]
    return [mapping.get(c, p["default"]) for c in p["cat"]]
