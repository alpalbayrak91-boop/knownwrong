"""polars top_k/bottom_k/LazyFrame.sort().head() returns smallest rows when the single by column is marked sorted."""


def cases():
    return [
        ("DataFrame.top_k after descending sort", True,
         {"op": "df_top_k", "a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 2,
          "presort": "desc", "reverse": False, "by_two": False}),
        ("DataFrame.bottom_k reverse=True after ascending sort", True,
         {"op": "df_bottom_k", "a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 2,
          "presort": "asc", "reverse": True, "by_two": False}),
        ("LazyFrame.sort(descending=True).head(k) after set_sorted", True,
         {"op": "lf_sort_head", "a": [1, 2, 2, 5], "b": [1, 2, 3, 4], "k": 2,
          "presort": "set_sorted", "reverse": False, "by_two": False}),
        ("DataFrame.top_k reverse=True asks for smallest", False,
         {"op": "df_top_k", "a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 2,
          "presort": "desc", "reverse": True, "by_two": False}),
        ("no prior sort or sorted flag", False,
         {"op": "df_top_k", "a": [5, 1, 10, 9], "b": [5, 1, 20, 9], "k": 2,
          "presort": "none", "reverse": False, "by_two": False}),
        ("k equals frame height", False,
         {"op": "df_top_k", "a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 4,
          "presort": "desc", "reverse": False, "by_two": False}),
        ("two by columns", False,
         {"op": "df_top_k", "a": [1, 1, 2, 2], "b": [1, 2, 1, 2], "k": 2,
          "presort": "asc", "reverse": False, "by_two": True}),
    ]


def _make_df(p):
    import polars as pl

    df = pl.DataFrame({"a": p["a"], "b": p["b"]})
    if p["presort"] == "asc":
        df = df.sort("a", descending=False)
    elif p["presort"] == "desc":
        df = df.sort("a", descending=True)
    elif p["presort"] == "set_sorted":
        df = df.sort("a", descending=False).set_sorted("a")
    return df


def observed(p):
    df = _make_df(p)
    by = ["a", "b"] if p["by_two"] else "a"
    op = p["op"]
    if op == "df_top_k":
        out = df.top_k(k=p["k"], by=by, reverse=p["reverse"])
    elif op == "df_bottom_k":
        out = df.bottom_k(k=p["k"], by=by, reverse=p["reverse"])
    elif op == "lf_top_k":
        out = df.lazy().top_k(k=p["k"], by=by, reverse=p["reverse"]).collect()
    elif op == "lf_bottom_k":
        out = df.lazy().bottom_k(k=p["k"], by=by, reverse=p["reverse"]).collect()
    else:
        # lf_sort_head: reverse=False means descending=True (largest k)
        out = df.lazy().sort(by, descending=not p["reverse"]).head(p["k"]).collect()
    return sorted(out["a"].to_list())


def expected(p):
    # Selecting the k largest (or k smallest) rows by "a" (or ("a", "b"))
    # depends only on the values, never on prior row order or sortedness flags.
    op = p["op"]
    wants_largest = p["reverse"] if op in ("df_bottom_k", "lf_bottom_k") else not p["reverse"]
    if p["by_two"]:
        pairs = sorted(zip(p["a"], p["b"]), reverse=wants_largest)
        return sorted(x for x, _ in pairs[:p["k"]])
    ordered = sorted(p["a"], reverse=wants_largest)
    return sorted(ordered[:p["k"]])
