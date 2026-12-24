"""A stale sortedness flag makes polars skip or reverse sorting of grouped min/max results."""

import datetime


def cases():
    return [
        ("asc pre-sort, nulls_last=True, max, sort desc", True,
         {"s": ["a", "b", "b", "b"], "z": [1, 2, 0, None],
          "pre_sort": "asc", "pre_nulls_last": True, "agg": "max",
          "post_desc": True, "post_nulls_last": True, "mo": True, "target": "df", "dtype": "Int64"}),
        ("asc pre-sort, default nulls_last=False, max, sort asc default", True,
         {"s": ["a", "b", "b", "b"], "z": [1, 2, 0, None],
          "pre_sort": "asc", "pre_nulls_last": False, "agg": "max",
          "post_desc": False, "post_nulls_last": False, "mo": True, "target": "df", "dtype": "Int64"}),
        ("desc pre-sort, default nulls_last=False, min, sort asc default", True,
         {"s": ["a", "b", "b", "b"], "z": [2, 1, 3, None],
          "pre_sort": "desc", "pre_nulls_last": False, "agg": "min",
          "post_desc": False, "post_nulls_last": False, "mo": True, "target": "df", "dtype": "Int64"}),
        ("String dtype, Series.sort() descending", True,
         {"s": ["a", "b", "b", "b"], "z": ["m", "z", "a", None],
          "pre_sort": "asc", "pre_nulls_last": True, "agg": "max",
          "post_desc": True, "post_nulls_last": False, "mo": True, "target": "series", "dtype": "String"}),
        ("Date dtype, DataFrame.sort() ascending", True,
         {"s": ["a", "b", "b", "b"], "z": [10, 20, 0, None],
          "pre_sort": "asc", "pre_nulls_last": False, "agg": "max",
          "post_desc": False, "post_nulls_last": False, "mo": True, "target": "df", "dtype": "Date"}),
        ("Boolean dtype, DataFrame.sort() ascending", True,
         {"s": ["a", "b", "a", "b"], "z": [False, False, True, None],
          "pre_sort": "asc", "pre_nulls_last": True, "agg": "max",
          "post_desc": False, "post_nulls_last": False, "mo": True, "target": "df", "dtype": "Boolean"}),
        ("no nulls in pre-sorted column", False,
         {"s": ["a", "b", "b", "b"], "z": [1, 2, 0, 1],
          "pre_sort": "asc", "pre_nulls_last": False, "agg": "max",
          "post_desc": True, "post_nulls_last": False, "mo": True, "target": "df", "dtype": "Int64"}),
        ("no pre-sort", False,
         {"s": ["b", "a", "b", "b"], "z": [2, 1, 0, None],
          "pre_sort": None, "pre_nulls_last": True, "agg": "max",
          "post_desc": True, "post_nulls_last": True, "mo": True, "target": "df", "dtype": "Int64"}),
        ("maintain_order=False", False,
         {"s": ["a", "b", "b", "b"], "z": [1, 2, 0, None],
          "pre_sort": "asc", "pre_nulls_last": True, "agg": "max",
          "post_desc": True, "post_nulls_last": True, "mo": False, "target": "df", "dtype": "Int64"}),
        ("group maxima already ascending", False,
         {"s": ["a", "b", "b", "b"], "z": [2, 1, 0, None],
          "pre_sort": "asc", "pre_nulls_last": True, "agg": "max",
          "post_desc": True, "post_nulls_last": True, "mo": True, "target": "df", "dtype": "Int64"}),
    ]


def _decode_vals(z, dtype):
    if dtype == "Date":
        base = datetime.date(2024, 1, 1)
        return [None if v is None else base + datetime.timedelta(days=int(v) + 20) for v in z]
    return z


def observed(p):
    import polars as pl

    dtype_map = {
        "Int64": pl.Int64,
        "Float64": pl.Float64,
        "String": pl.String,
        "Date": pl.Date,
        "Boolean": pl.Boolean,
    }
    vals = _decode_vals(p["z"], p["dtype"])
    df = pl.DataFrame({
        "s": p["s"],
        "z": pl.Series(vals, dtype=dtype_map[p["dtype"]]),
    })
    if p["pre_sort"] is not None:
        df = df.sort("z", descending=p["pre_sort"] == "desc", nulls_last=p["pre_nulls_last"])
    grouped = df.group_by("s", maintain_order=p["mo"]).agg(
        getattr(pl.col("z"), p["agg"])().alias("v")
    )
    if p["target"] == "series":
        out = grouped["v"].sort(descending=p["post_desc"], nulls_last=p["post_nulls_last"]).to_list()
    else:
        out = grouped.sort("v", descending=p["post_desc"], nulls_last=p["post_nulls_last"])["v"].to_list()
    if p["dtype"] == "Date":
        return [None if d is None else d.isoformat() for d in out]
    return out


def expected(p):
    vals = _decode_vals(p["z"], p["dtype"])
    groups = {}
    for k, v in zip(p["s"], vals):
        if k not in groups:
            groups[k] = v
        elif v is None:
            continue
        elif groups[k] is None:
            groups[k] = v
        elif p["agg"] == "max" and v > groups[k]:
            groups[k] = v
        elif p["agg"] == "min" and v < groups[k]:
            groups[k] = v
    non_null = sorted([v for v in groups.values() if v is not None], reverse=p["post_desc"])
    nulls = [None for v in groups.values() if v is None]
    res = (non_null + nulls) if p["post_nulls_last"] else (nulls + non_null)
    if p["dtype"] == "Date":
        return [None if d is None else d.isoformat() for d in res]
    return res
