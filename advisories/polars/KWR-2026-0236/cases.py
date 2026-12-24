"""polars list.set_intersection and set_symmetric_difference read the entire backing buffer of a broadcast right string/binary list."""


def cases():
    return [
        ("str set_intersection overlap, filtered self cross join", True,
         {"layout": "cross", "dtype": "str", "method": "set_intersection",
          "left": ["seq1", "seq2", "seq3"], "right": ["seq2", "seq3", "seq4"]}),
        ("str set_intersection disjoint, filtered self cross join", True,
         {"layout": "cross", "dtype": "str", "method": "set_intersection",
          "left": ["seq1", "seq2"], "right": ["seq3", "seq4"]}),
        ("str set_symmetric_difference overlap, filtered self cross join", True,
         {"layout": "cross", "dtype": "str", "method": "set_symmetric_difference",
          "left": ["seq1", "seq2", "seq3"], "right": ["seq2", "seq3", "seq4"]}),
        ("binary set_intersection overlap, filtered self cross join", True,
         {"layout": "cross", "dtype": "binary", "method": "set_intersection",
          "left": ["a", "b", "c"], "right": ["b", "c", "d"]}),
        ("str set_intersection, head(1) broadcast right", True,
         {"layout": "head", "dtype": "str", "method": "set_intersection",
          "left": ["seq1", "seq2", "seq3"], "right": ["seq2", "seq3", "seq4"], "extra": ["seq1"]}),
        ("str set_symmetric_difference, head(1) broadcast right", True,
         {"layout": "head", "dtype": "str", "method": "set_symmetric_difference",
          "left": ["seq1", "seq2"], "right": ["seq2", "seq3"], "extra": ["seq9"]}),
        ("int set_intersection, filtered self cross join", False,
         {"layout": "cross", "dtype": "int", "method": "set_intersection",
          "left": [1, 2, 3], "right": [2, 3, 4]}),
        ("str set_intersection, literal right", False,
         {"layout": "literal", "dtype": "str", "method": "set_intersection",
          "left": ["seq1", "seq2", "seq3"], "right": ["seq2", "seq3", "seq4"]}),
        ("str set_intersection, direct two-row column", False,
         {"layout": "direct", "dtype": "str", "method": "set_intersection",
          "left": ["seq1", "seq2", "seq3"], "right": ["seq2", "seq3", "seq4"]}),
        ("str set_union, filtered self cross join", False,
         {"layout": "cross", "dtype": "str", "method": "set_union",
          "left": ["seq1", "seq2", "seq3"], "right": ["seq2", "seq3", "seq4"]}),
        ("str set_difference, filtered self cross join", False,
         {"layout": "cross", "dtype": "str", "method": "set_difference",
          "left": ["seq1", "seq2", "seq3"], "right": ["seq2", "seq3", "seq4"]}),
    ]


def _cast(vals, dtype):
    if dtype == "binary":
        return [v.encode("utf-8") if isinstance(v, str) else v for v in vals]
    return list(vals)


def observed(p):
    import polars as pl

    left = _cast(p["left"], p["dtype"])
    right = _cast(p["right"], p["dtype"])
    inner = {"str": pl.String, "binary": pl.Binary, "int": pl.Int64}[p["dtype"]]
    ltype = pl.List(inner)
    fn = getattr(pl.col("sequence_set").list, p["method"])

    if p["layout"] == "direct":
        pairs = pl.DataFrame(
            {"sequence_set": [left, left], "sequence_set_2": [right, right]},
            schema={"sequence_set": ltype, "sequence_set_2": ltype},
        )
        res = pairs.with_columns(fn(pl.col("sequence_set_2")).alias("out"))["out"][0].to_list()
    elif p["layout"] == "literal":
        df = pl.DataFrame({"sequence_set": [left]}, schema={"sequence_set": ltype})
        res = df.with_columns(fn(right).alias("out"))["out"][0].to_list()
    elif p["layout"] == "head":
        extra = _cast(p.get("extra", left), p["dtype"])
        df = pl.DataFrame(
            {"sequence_set": [left, left], "sequence_set_2": [right, extra]},
            schema={"sequence_set": ltype, "sequence_set_2": ltype},
        )
        res = df.with_columns(fn(pl.col("sequence_set_2").head(1)).alias("out"))["out"][0].to_list()
    else:
        df = pl.DataFrame(
            {"filename": ["file_a", "file_b"], "sequence_set": [left, right]},
            schema={"filename": pl.String, "sequence_set": ltype},
        )
        pairs = df.join(df, how="cross", suffix="_2").filter(
            pl.col("filename") < pl.col("filename_2")
        )
        res = pairs.with_columns(fn(pl.col("sequence_set_2")).alias("out"))["out"][0].to_list()

    if p["dtype"] == "binary":
        res = [x.decode("utf-8") if isinstance(x, bytes) else x for x in res]
    return res


def expected(p):
    a, b = set(p["left"]), set(p["right"])
    m = p["method"]
    if m == "set_intersection":
        r = a & b
    elif m == "set_union":
        r = a | b
    elif m == "set_difference":
        r = a - b
    else:
        r = a ^ b
    return sorted(r)


def same(a, b):
    # Set operation element order is not part of the contract.
    return sorted(a) == sorted(b)
