"""polars #11050: concat_str / str.concat inherits first column dtype instead of Utf8."""


def cases():
    return [
        ("direct concat_str([int, str]), fill_null(int)", True,
         {"mode": "direct", "a": [0], "repr": ["Zero"], "fallback": [0], "first": "a", "fb_kind": "int"}),
        ("join concat_str([int, str]), fill_null(int), sorted", True,
         {"mode": "join", "a": [1, 2], "repr": ["One", "Two"], "fallback": [1, 2], "first": "a", "fb_kind": "int"}),
        ("direct concat_str([float, str]), fill_null(float)", True,
         {"mode": "direct", "a": [1.5], "repr": ["Half"], "fallback": [9.9], "first": "a", "fb_kind": "float"}),
        ("vertical str.concat on int, fill_null(int)", True,
         {"mode": "vertical", "a": [1, 2], "repr": ["One", "Two"], "fallback": [9, 8], "first": "a", "fb_kind": "int"}),
        ("fallback already Utf8", False,
         {"mode": "direct", "a": [0], "repr": ["Zero"], "fallback": ["0"], "first": "a", "fb_kind": "str"}),
        ("string-first concat_str([str, int])", False,
         {"mode": "direct", "a": [0], "repr": ["Zero"], "fallback": [0], "first": "repr", "fb_kind": "int"}),
        ("join string-first concat_str([str, int])", False,
         {"mode": "join", "a": [1, 2], "repr": ["One", "Two"], "fallback": [1, 2], "first": "repr", "fb_kind": "int"}),
    ]


def observed(p):
    import polars as pl

    cols = [p["first"], "repr" if p["first"] == "a" else "a"]
    mode = p["mode"]
    if mode == "vertical":
        out = (
            pl.LazyFrame({"a": p["a"], "fb": p["fallback"]})
            .select(pl.col("a").str.concat("-").fill_null(pl.col("fb")).alias("out"))
            .collect()
        )
        return sorted(out["out"].to_list(), key=str)
    if mode == "join":
        table = pl.LazyFrame({"a": p["a"]})
        decoding = (
            pl.LazyFrame({"a": p["a"], "repr": p["repr"]})
            .select("a", pl.concat_str(cols, separator=" - ").alias("a_repr"))
        )
        fallback = pl.LazyFrame({"a": p["a"], "fb": p["fallback"]})
        out = (
            table
            .join(decoding, on="a")
            .join(fallback, on="a")
            .select(pl.col("a_repr").fill_null(pl.col("fb")).alias("out"))
            .collect()
        )
        return sorted(out["out"].to_list(), key=str)
    out = (
        pl.LazyFrame({"a": p["a"], "repr": p["repr"], "fb": p["fallback"]})
        .select(pl.concat_str(cols, separator=" - ").fill_null(pl.col("fb")).alias("out"))
        .collect()
    )
    return sorted(out["out"].to_list(), key=str)


def expected(p):
    if p["mode"] == "vertical":
        return ["-".join(str(v) for v in p["a"])]
    if p["first"] == "a":
        res = ["%s - %s" % (a, r) for a, r in zip(p["a"], p["repr"])]
    else:
        res = ["%s - %s" % (r, a) for a, r in zip(p["a"], p["repr"])]
    return sorted(res, key=str)
