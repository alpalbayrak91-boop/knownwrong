"""polars: lazy select with pl.len() next to a slice expression counts the sliced frame."""


def cases():
    return [
        ("first + len, 3 rows", True, {"a": [1, 2, 3], "slice": "first", "k": 1}),
        ("head(2) + len, 5 rows", True, {"a": [1, 2, 3, 4, 5], "slice": "head", "k": 2}),
        ("tail(2) + len, 4 rows", True, {"a": [1, 2, 3, 4], "slice": "tail", "k": 2}),
        ("slice(0,2) + len, 6 rows", True, {"a": [1, 2, 3, 4, 5, 6], "slice": "slice", "k": 2}),
        ("max + len, 3 rows (no slice)", False, {"a": [1, 2, 3], "slice": "max", "k": 1}),
        ("first + len, 1 row (slice length equals input length)", False, {"a": [7], "slice": "first", "k": 1}),
        ("head(3) + len, 3 rows (slice covers whole frame)", False, {"a": [1, 2, 3], "slice": "head", "k": 3}),
        ("slice(0,3) + len, 3 rows (slice covers whole frame)", False, {"a": [1, 2, 3], "slice": "slice", "k": 3}),
    ]


def observed(p):
    import polars as pl

    # Build the frame from a dict of columns (works on every release).
    lf = pl.DataFrame({"a": p["a"]}).lazy()
    col = pl.col("a")
    if p["slice"] == "first":
        s = col.first()
    elif p["slice"] == "head":
        s = col.head(p["k"])
    elif p["slice"] == "tail":
        s = col.tail(p["k"])
    elif p["slice"] == "slice":
        s = col.slice(0, p["k"])
    else:
        s = col.max()
    out = lf.select(s=s, n=pl.len()).collect().to_dicts()[0]
    return {"s": out["s"], "n": int(out["n"])}


def expected(p):
    # pl.len() is documented as "the number of rows in the context"; the context of the
    # select is the whole input frame, so n is always the input row count, independent of
    # any slice expression selected alongside it.
    # A select with a single slice expression yields a length-1 frame whose value is the
    # first element of the sliced column (first/head/tail/slice all return a Series, and
    # a length-1 select keeps its single row).
    a = p["a"]
    if p["slice"] == "first":
        s = a[0]
    elif p["slice"] == "head":
        s = a[: p["k"]][0]
    elif p["slice"] == "tail":
        s = a[-p["k"]:][0]
    elif p["slice"] == "slice":
        s = a[0: p["k"]][0]
    else:
        s = max(a)
    return {"s": s, "n": len(a)}
