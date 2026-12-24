"""Leading fractional zeros make str.to_decimal infer too small a scale."""


def cases():
    return [
        ("2.04 with 1.2", True, {"values": ["1.2", "2.04"]}),
        ("both fractions start with zero", True,
         {"values": ["1.02", "2.04"]}),
        ("three-digit fractions with leading zeros", True,
         {"values": ["1.021", "2.041"]}),
        ("only the wider value is corrupted", True,
         {"values": ["1.21", "2.041"]}),
        ("negative value with leading fractional zero", True,
         {"values": ["-2.04", "1.2"]}),
        ("missing integer part .04", True,
         {"values": [".04", "1.2"], "api": "series"}),
        ("0.005 with 1.23 collapses to 0.00", True,
         {"values": ["0.005", "1.23"]}),
        ("no leading fractional zeros", False,
         {"values": ["1.21", "2.41"]}),
        ("another value forces sufficient scale", False,
         {"values": ["1.213", "2.041"]}),
        ("trailing rather than leading zeros", False,
         {"values": ["1.20", "2.40"]}),
    ]


def observed(p):
    import inspect
    import polars as pl

    api = p.get("api", "expr")
    if api == "series":
        convert = pl.Series("dec", p["values"], dtype=pl.String).str.to_decimal
        kwargs = {}
        if "scale" in inspect.signature(convert).parameters:
            kwargs["scale"] = max(len(s.partition(".")[2]) for s in p["values"] if s is not None)
        out = convert(**kwargs)
    else:
        convert = pl.col("dec").str.to_decimal
        kwargs = {}
        # Later APIs require an explicit scale. Supply the full fractional width only
        # where that public parameter exists; the affected API still exercises inference.
        if "scale" in inspect.signature(convert).parameters:
            kwargs["scale"] = max(len(s.partition(".")[2]) for s in p["values"] if s is not None)
        df = pl.DataFrame({"dec": p["values"]}, schema={"dec": pl.String})
        out = df.with_columns(convert(**kwargs))["dec"]
    return [None if v is None else float(v) for v in out.to_list()]


def expected(p):
    # A decimal string denotes its exact base-10 numeric value; storage scale must
    # not change that value. The standard-library Decimal parser preserves it exactly.
    from decimal import Decimal

    return [None if s is None else float(Decimal(s)) for s in p["values"]]
