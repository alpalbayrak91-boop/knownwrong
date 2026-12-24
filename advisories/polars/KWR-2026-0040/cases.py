"""polars #11050: concat_str inherits first column dtype instead of Utf8 and breaks fill_null."""


def cases():
    return [
        ("direct concat_str([int, str]), fill_null(int)", True,
         {"mode": "direct", "a": [0], "repr": ["Zero"], "fallback": [0], "first": "a", "fb_kind": "int"}),
        ("direct concat_str([int, str]) with null row, fill_null(int)", True,
         {"mode": "direct", "a": [1, 2], "repr": ["One", None], "fallback": [9, 8], "first": "a", "fb_kind": "int"}),
        ("join concat_str([int, str]), fill_null(int), duplicate keys", True,
         {"mode": "join", "a": [1, 1, 2], "repr": ["One", "Uno", "Two"], "fallback": [10, 10, 20], "first": "a", "fb_kind": "int"}),
        ("direct concat_str([float, str]), fill_null(float)", True,
         {"mode": "direct", "a": [1.5], "repr": ["Half"], "fallback": [9.5], "first": "a", "fb_kind": "float"}),
        ("direct concat_str([int, str]), fill_null(literal int)", True,
         {"mode": "direct", "a": [1, 2], "repr": ["One", None], "fallback": [99, 99], "first": "a", "fb_kind": "int", "literal_fb": True}),
        ("fallback already Utf8", False,
         {"mode": "direct", "a": [0, 1], "repr": ["Zero", None], "fallback": ["0", "9"], "first": "a", "fb_kind": "str"}),
        ("string-first concat_str([str, int])", False,
         {"mode": "direct", "a": [0, 1], "repr": ["Zero", None], "fallback": [0, 9], "first": "repr", "fb_kind": "int"}),
        ("join string-first concat_str([str, int])", False,
         {"mode": "join", "a": [1, 2], "repr": ["One", "Two"], "fallback": [1, 2], "first": "repr", "fb_kind": "int"}),
    ]


def observed(p):
    import polars as pl

    cols = [p["first"], "repr" if p["first"] == "a" else "a"]
    fb_expr = p["fallback"][0] if p.get("literal_fb") else pl.col("fb")
    if p["mode"] == "join":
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
            .select(pl.col("a_repr").fill_null(fb_expr).alias("out"))
            .collect()
        )
        return sorted(out["out"].to_list(), key=str)
    lf = pl.LazyFrame({"a": p["a"], "repr": p["repr"], "fb": p["fallback"]})
    if p.get("eager"):
        out = lf.collect().select(pl.concat_str(cols, separator=" - ").fill_null(fb_expr).alias("out"))
    else:
        out = lf.select(pl.concat_str(cols, separator=" - ").fill_null(fb_expr).alias("out")).collect()
    return sorted(out["out"].to_list(), key=str)


def _format_cell(a, r, fb, first):
    if a is None or r is None:
        return str(fb)
    return ("%s - %s" % (a, r)) if first == "a" else ("%s - %s" % (r, a))


def expected(p):
    first = p["first"]
    a_vals = p["a"]
    r_vals = p["repr"]
    fb_vals = p["fallback"]
    lit = p.get("literal_fb", False)
    if p["mode"] == "join":
        res = []
        for a_t in a_vals:
            for a_d, r_d in zip(a_vals, r_vals):
                if a_d == a_t:
                    for a_f, fb_f in zip(a_vals, fb_vals):
                        if a_f == a_t:
                            fb = fb_vals[0] if lit else fb_f
                            res.append(_format_cell(a_d, r_d, fb, first))
        return sorted(res, key=str)
    res = [
        _format_cell(a, r, fb_vals[0] if lit else fb, first)
        for a, r, fb in zip(a_vals, r_vals, fb_vals)
    ]
    return sorted(res, key=str)
