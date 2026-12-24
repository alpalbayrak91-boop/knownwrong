"""polars streaming unique returns wrong dtype and values for unsigned arithmetic with an untyped negative right literal."""


def cases():
    return [
        ("u32 * -2, streaming", True,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "UInt32", "engine": "streaming", "maintain_order": False}),
        ("u8 * -2, streaming", True,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "UInt8", "engine": "streaming", "maintain_order": False}),
        ("u64 // -2, streaming", True,
         {"u": [1, 5], "k": -2, "op": "//", "dtype": "UInt64", "engine": "streaming", "maintain_order": False}),
        ("u32 % -2, streaming", True,
         {"u": [1, 2], "k": -2, "op": "%", "dtype": "UInt32", "engine": "streaming", "maintain_order": False}),
        ("u32 empty * -2, streaming (wrong schema)", True,
         {"u": [], "k": -2, "op": "*", "dtype": "UInt32", "engine": "streaming", "maintain_order": False}),
        ("u32 * -2, in-memory", False,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "UInt32", "engine": "in-memory", "maintain_order": False}),
        ("u32 * -2, maintain_order=True", False,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "UInt32", "engine": "streaming", "maintain_order": True}),
        ("u32 * +2, streaming", False,
         {"u": [1, 2], "k": 2, "op": "*", "dtype": "UInt32", "engine": "streaming", "maintain_order": False}),
        ("i32 * -2, streaming", False,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "Int32", "engine": "streaming", "maintain_order": False}),
        ("u32 + -2, streaming", False,
         {"u": [1, 2], "k": -2, "op": "+", "dtype": "UInt32", "engine": "streaming", "maintain_order": False}),
        ("u32 * typed lit(-2, Int64), streaming", False,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "UInt32", "engine": "streaming", "maintain_order": False, "typed_lit": True}),
    ]


def observed(p):
    import polars as pl

    dt_map = {
        "UInt8": pl.UInt8, "UInt16": pl.UInt16, "UInt32": pl.UInt32, "UInt64": pl.UInt64,
        "Int8": pl.Int8, "Int16": pl.Int16, "Int32": pl.Int32, "Int64": pl.Int64,
    }
    dt = dt_map[p["dtype"]]
    rhs = pl.lit(p["k"], dtype=pl.Int64) if p.get("typed_lit") else p["k"]
    col = pl.col("u")
    expr = {
        "*": col * rhs,
        "//": col // rhs,
        "%": col % rhs,
        "+": col + rhs,
        "-": col - rhs,
    }[p["op"]]
    n = len(p["u"])
    lf = (
        pl.DataFrame({
            "s": pl.Series([f"r{i}" for i in range(n)], dtype=pl.String),
            "u": pl.Series(p["u"], dtype=dt),
        })
        .lazy()
        .with_columns(expr.alias("x"))
        .unique(subset=["s", "u", "x"], maintain_order=p["maintain_order"])
    )
    df = lf.collect(engine=p["engine"]).sort("s")
    return {"dtype": str(df.schema["x"]), "values": [None if v is None else int(v) for v in df["x"].to_list()]}


def expected(p):
    # Plain integer arithmetic matching Polars widening rules for unsigned/signed dtypes.
    dt = p["dtype"]
    k = p["k"]
    op = p["op"]
    if p.get("typed_lit"):
        widen = {"UInt8": "Int64", "UInt16": "Int64", "UInt32": "Int64", "UInt64": "Float64",
                 "Int8": "Int64", "Int16": "Int64", "Int32": "Int64", "Int64": "Int64"}[dt]
    elif dt.startswith("UInt") and (k < 0 or op == "-"):
        widen = {"UInt8": "Int16", "UInt16": "Int32", "UInt32": "Int64", "UInt64": "Int64"}[dt]
    else:
        widen = dt

    def calc(u):
        if u is None:
            return None
        if op == "*":
            return u * k
        if op == "//":
            return u // k
        if op == "%":
            return u % k
        if op == "+":
            return u + k
        return u - k

    return {"dtype": widen, "values": [calc(u) for u in p["u"]]}
