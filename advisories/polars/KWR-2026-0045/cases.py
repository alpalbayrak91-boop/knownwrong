"""polars streaming unique returns wrong dtype and values for integer arithmetic with an out-of-range untyped right literal."""

_BOUNDS = {
    "UInt8": (0, 255),
    "UInt16": (0, 65535),
    "UInt32": (0, 2**32 - 1),
    "UInt64": (0, 2**64 - 1),
    "Int8": (-128, 127),
    "Int16": (-32768, 32767),
    "Int32": (-(2**31), 2**31 - 1),
    "Int64": (-(2**63), 2**63 - 1),
}


def cases():
    return [
        ("u32 * -2, streaming", True,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "UInt32", "engine": "streaming", "maintain_order": False}),
        ("u8 * -2, streaming", True,
         {"u": [1, 2], "k": -2, "op": "*", "dtype": "UInt8", "engine": "streaming", "maintain_order": False}),
        ("i8 * 1000, streaming", True,
         {"u": [1, 2], "k": 1000, "op": "*", "dtype": "Int8", "engine": "streaming", "maintain_order": False}),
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


def _widened_dtype(dt, k):
    lo, hi = _BOUNDS[dt]
    if lo <= k <= hi:
        return dt
    if dt.startswith("UInt"):
        if k < 0:
            for cand in ("Int16", "Int32", "Int64"):
                clo, chi = _BOUNDS[cand]
                if clo <= k <= chi and _BOUNDS[dt][1] < chi or cand == "Int64":
                    return cand
        for cand in ("UInt16", "UInt32", "UInt64"):
            if _BOUNDS[cand][0] <= k <= _BOUNDS[cand][1] and _BOUNDS[cand][1] >= hi:
                return cand
        return "Int64"
    for cand in ("Int16", "Int32", "Int64"):
        clo, chi = _BOUNDS[cand]
        if clo <= k <= chi and chi >= hi:
            return cand
    return "Int64"


def expected(p):
    # Plain integer arithmetic matching Polars widening rules for unsigned/signed dtypes.
    dt = p["dtype"]
    k = p["k"]
    op = p["op"]
    if p.get("typed_lit"):
        widen = {"UInt8": "Int64", "UInt16": "Int64", "UInt32": "Int64", "UInt64": "Float64",
                 "Int8": "Int64", "Int16": "Int64", "Int32": "Int64", "Int64": "Int64"}[dt]
    else:
        widen = _widened_dtype(dt, k)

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
        res = u - k
        if widen.startswith("UInt") and res < 0:
            bits = int(widen[4:])
            return res % (1 << bits)
        return res

    return {"dtype": widen, "values": [calc(u) for u in p["u"]]}
