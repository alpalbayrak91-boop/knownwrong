"""polars when/then/otherwise corrupts struct validity when broadcasting a length-1 struct against a nullable struct column."""


def cases():
    return [
        ("otherwise first() struct broadcast, mask [F, T], left has null", True,
         {"mask": [False, True], "if_true": [None, {"foo": 0, "bar": "1"}],
          "if_false": [{"foo": 0, "bar": "1"}, {"foo": 0, "bar": "1"}], "branch": "otherwise", "agg": "first"}),
        ("otherwise first() struct broadcast, mask [T, T], left has null", True,
         {"mask": [True, True], "if_true": [None, {"foo": 7, "bar": "x"}],
          "if_false": [{"foo": 1, "bar": "a"}, {"foo": 2, "bar": "b"}], "branch": "otherwise", "agg": "first"}),
        ("then first() struct broadcast, mask [T, F], right has null", True,
         {"mask": [True, False], "if_true": [{"foo": 0, "bar": "1"}, {"foo": 2, "bar": "b"}],
          "if_false": [{"foo": 5, "bar": "t"}, None], "branch": "then", "agg": "first"}),
        ("then last() struct broadcast, mask [T, F], right has null", True,
         {"mask": [True, False], "if_true": [{"foo": 1, "bar": "a"}, {"foo": 2, "bar": "b"}],
          "if_false": [{"foo": 5, "bar": "t"}, None], "branch": "then", "agg": "last"}),
        ("full-length struct otherwise needs no broadcast", False,
         {"mask": [False, True], "if_true": [None, {"foo": 0, "bar": "1"}],
          "if_false": [{"foo": 0, "bar": "1"}, {"foo": 0, "bar": "1"}], "branch": "otherwise", "agg": "none"}),
        ("otherwise first() struct broadcast, left has no nulls", False,
         {"mask": [False, True], "if_true": [{"foo": 1, "bar": "a"}, {"foo": 2, "bar": "b"}],
          "if_false": [{"foo": 9, "bar": "z"}, {"foo": 8, "bar": "y"}], "branch": "otherwise", "agg": "first"}),
        ("otherwise first() integer broadcast with null left", False,
         {"mask": [False, True], "if_true": [None, 1],
          "if_false": [4, 5], "branch": "otherwise", "agg": "first"}),
    ]


def observed(p):
    import polars as pl

    sample_val = next((v for v in p["if_false"] + p["if_true"] if v is not None), None)
    is_struct = isinstance(sample_val, dict)
    value_dtype = pl.Struct({"foo": pl.Int32, "bar": pl.String}) if is_struct else pl.Int64
    df = pl.DataFrame(
        {"mask": p["mask"], "if_true": p["if_true"], "if_false": p["if_false"]},
        schema={"mask": pl.Boolean, "if_true": value_dtype, "if_false": value_dtype},
    )
    if p["agg"] == "none":
        th, oth = pl.col("if_true"), pl.col("if_false")
    elif p["branch"] == "otherwise":
        th = pl.col("if_true")
        oth = pl.col("if_false").first() if p["agg"] == "first" else pl.col("if_false").last()
    else:
        th = pl.col("if_true").first() if p["agg"] == "first" else pl.col("if_true").last()
        oth = pl.col("if_false")
    out = df.select(pl.when(pl.col("mask")).then(th).otherwise(oth).alias("out"))
    values = out["out"].to_list()
    if is_struct:
        return [None if v is None else [v["foo"], v["bar"]] for v in values]
    return [None if v is None else int(v) for v in values]


def expected(p):
    n = len(p["mask"])
    if p["agg"] == "none":
        left, right = p["if_true"], p["if_false"]
    elif p["branch"] == "otherwise":
        left = p["if_true"]
        scalar = p["if_false"][0] if p["agg"] == "first" else p["if_false"][-1]
        right = [scalar] * n
    else:
        scalar = p["if_true"][0] if p["agg"] == "first" else p["if_true"][-1]
        left = [scalar] * n
        right = p["if_false"]
    out = []
    for mask, if_true, if_false in zip(p["mask"], left, right):
        value = if_true if mask else if_false
        if value is None:
            out.append(None)
        elif isinstance(value, dict):
            out.append([value["foo"], value["bar"]])
        else:
            out.append(value)
    return out
