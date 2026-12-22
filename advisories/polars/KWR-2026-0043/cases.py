"""polars.concat over Exprs returns values out of order instead of stacking them when the new streaming engine is on."""


def cases():
    return [
        ("two columns, streaming", True, {"cols": {"a": [1, 2], "b": [3, 4]}, "exprs": ["a", "b"], "streaming": True}),
        ("three columns, streaming", True, {"cols": {"a": [1, 2], "b": [3, 4], "c": [5, 6]}, "exprs": ["a", "b", "c"], "streaming": True}),
        ("two columns, three rows, streaming", True, {"cols": {"a": [1, 2, 3], "b": [10, 20, 30]}, "exprs": ["a", "b"], "streaming": True}),
        ("two columns, in-memory", False, {"cols": {"a": [1, 2], "b": [3, 4]}, "exprs": ["a", "b"], "streaming": False}),
        ("three columns, in-memory", False, {"cols": {"a": [1, 2], "b": [3, 4], "c": [5, 6]}, "exprs": ["a", "b", "c"], "streaming": False}),
        ("single expr, streaming", False, {"cols": {"a": [1, 2], "b": [3, 4]}, "exprs": ["a"], "streaming": True}),
        ("one-row columns, streaming", False, {"cols": {"a": [1], "b": [2]}, "exprs": ["a", "b"], "streaming": True}),
    ]


def observed(p):
    import os
    os.environ["POLARS_AUTO_NEW_STREAMING"] = "1" if p["streaming"] else "0"
    import polars as pl
    df = pl.DataFrame(p["cols"])
    exprs = [pl.col(c) for c in p["exprs"]]
    out = df.select(pl.concat(exprs))
    return out.to_series().to_list()


def expected(p):
    # pl.concat of expressions stacks the columns one after another (vertical concatenation),
    # as documented and as produced by the in-memory engine: all of column a, then all of b, ...
    result = []
    for c in p["exprs"]:
        result.extend(p["cols"][c])
    return result
