"""polars.Series corrupts nested strings in direct Arrow list<large_string> imports."""


def cases():
    return [
        ("list[str], one short string per row", True, {"rows": [["a"], ["b"]]}),
        ("list[str], two-character strings", True, {"rows": [["ab"], ["cd"]]}),
        ("list[str], multiple strings per row", True, {"rows": [["a", "b"], ["c", "d"]]}),
        # Near misses: remove the nesting, change the child type, or change the
        # nested container from a variable-size list to a struct.
        ("flat string array is not nested", False, {"rows": ["a", "b"]}),
        ("list array with a non-string child", False, {"rows": [[1], [2]]}),
        ("struct array with a string child", False, {"rows": [{"x": "a"}, {"x": "b"}]}),
    ]


def observed(p):
    import polars as pl

    s = pl.Series("c", p["rows"])
    return pl.Series("c", s.to_arrow()).to_list()


def expected(p):
    # Series.to_arrow() documents "Convert this Series to an Arrow Array".
    # Constructing a Series from that array must preserve its values, so rebuild
    # the input as fresh plain-Python containers; these are not stored answers.
    rows = p["rows"]
    if isinstance(rows[0], list):
        return [list(row) for row in rows]
    if isinstance(rows[0], dict):
        return [dict(row) for row in rows]
    return list(rows)
