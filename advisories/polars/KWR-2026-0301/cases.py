"""A Series literal is misaligned when the trailing unique permits reordering.

Polars issue #24355, fixed by #24354.
"""


def cases():
    keys = ["A", "B", "C", "D", "E"]
    return [
        ("default trailing unique, string Series", True,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"],
          "mode": "default"}),
        ("default trailing unique, integer Series", True,
         {"keys": keys, "values": [10, 20, 30, 40, 50],
          "mode": "default"}),
        ("default trailing unique, reversed string Series", True,
         {"keys": keys, "values": ["E", "D", "C", "B", "A"],
          "mode": "default"}),
        ("no trailing unique", False,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"],
          "mode": "none"}),
        ("order-preserving trailing unique", False,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"],
          "mode": "ordered"}),
        ("collect before trailing unique", False,
         {"keys": keys, "values": ["A", "B", "C", "D", "E"],
          "mode": "materialized"}),
    ]


def observed(p):
    import polars as pl

    # DataFrame.lazy() and the named Series constructor work on both the
    # earliest releases and releases with the public LazyFrame constructor.
    lf = pl.DataFrame({"a": p["keys"]}).lazy().unique(maintain_order=True)
    values = pl.Series("v", p["values"])
    lf = lf.with_columns(pl.lit(values).alias("v"))

    if p["mode"] == "materialized":
        # The eager unique cannot be optimized together with the projection.
        df = lf.collect().unique().sort("a")
    else:
        if p["mode"] == "default":
            lf = lf.unique()
        elif p["mode"] == "ordered":
            lf = lf.unique(maintain_order=True)
        df = lf.collect().sort("a")

    return [df["a"].to_list(), df["v"].to_list()]


def expected(p):
    # unique(maintain_order=True) promises to "Maintain the order of the rows".
    # All keys are distinct, so neither unique removes a row. A full-height
    # Series literal is assigned by row position, hence keys[i] belongs with
    # values[i]; observed() finally sorts those pairs by key.
    rows = sorted(zip(p["keys"], p["values"]), key=lambda row: row[0])
    return [[row[0] for row in rows], [row[1] for row in rows]]
