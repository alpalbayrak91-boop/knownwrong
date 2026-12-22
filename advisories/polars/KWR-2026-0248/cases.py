"""polars when/then/otherwise nulls false rows instead of broadcasting a struct fallback."""


def cases():
    return [
        ("first() struct broadcast, mask [F, T]", True,
         {"mask": [False, True], "if_true": [None, {"foo": 0, "bar": "1"}],
          "if_false": [{"foo": 0, "bar": "1"}, {"foo": 0, "bar": "1"}], "agg": "first"}),
        ("first() struct broadcast, mask [F, F, T]", True,
         {"mask": [False, False, True], "if_true": [None, None, {"foo": 7, "bar": "x"}],
          "if_false": [{"foo": 1, "bar": "a"}, {"foo": 2, "bar": "b"}, {"foo": 3, "bar": "c"}],
          "agg": "first"}),
        ("last() struct broadcast, mask [T, F]", True,
         {"mask": [True, False], "if_true": [{"foo": 5, "bar": "t"}, None],
          "if_false": [{"foo": 1, "bar": "a"}, {"foo": 2, "bar": "b"}], "agg": "last"}),
        ("full-length struct otherwise needs no broadcast", False,
         {"mask": [False, True], "if_true": [None, {"foo": 0, "bar": "1"}],
          "if_false": [{"foo": 0, "bar": "1"}, {"foo": 0, "bar": "1"}], "agg": "none"}),
        ("first() struct broadcast but every mask is true", False,
         {"mask": [True, True], "if_true": [{"foo": 1, "bar": "a"}, {"foo": 2, "bar": "b"}],
          "if_false": [{"foo": 9, "bar": "z"}, {"foo": 8, "bar": "y"}], "agg": "first"}),
        ("first() integer broadcast with every mask false", False,
         {"mask": [False, False], "if_true": [None, None],
          "if_false": [4, 5], "agg": "first"}),
    ]


def observed(p):
    import polars as pl

    is_struct = isinstance(p["if_false"][0], dict)
    value_dtype = pl.Struct({"foo": pl.Int32, "bar": pl.String}) if is_struct else pl.Int64
    df = pl.DataFrame(
        {"mask": p["mask"], "if_true": p["if_true"], "if_false": p["if_false"]},
        schema={"mask": pl.Boolean, "if_true": value_dtype, "if_false": value_dtype},
    )
    if p["agg"] == "first":
        other = pl.col("if_false").first()
    elif p["agg"] == "last":
        other = pl.col("if_false").last()
    else:
        other = pl.col("if_false")
    out = df.select(
        pl.when(pl.col("mask")).then(pl.col("if_true")).otherwise(other)
    )
    values = out.to_series().to_list()
    if is_struct:
        return [None if v is None else [v["foo"], v["bar"]] for v in values]
    return [None if v is None else int(v) for v in values]


def expected(p):
    # Polars documents then as "Values to return in case of the predicate being true"
    # and otherwise as "Values to return in case of the predicate being false".
    # A length-1 first()/last() result is broadcast, so it is the fallback on every row.
    n = len(p["mask"])
    if p["agg"] == "first":
        other = [p["if_false"][0]] * n
    elif p["agg"] == "last":
        other = [p["if_false"][-1]] * n
    else:
        other = p["if_false"]
    out = []
    for mask, if_true, if_false in zip(p["mask"], p["if_true"], other):
        value = if_true if mask else if_false
        if value is None:
            out.append(None)
        elif isinstance(value, dict):
            out.append([value["foo"], value["bar"]])
        else:
            out.append(value)
    return out
