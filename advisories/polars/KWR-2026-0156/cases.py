"""polars.DataFrame.write_ndjson writes a masked-out list into a later non-null row."""
import json


def cases():
    return [
        ("masked middle row, single column", True,
         {"rows": [[1, 2], [3, 4], [5, 6]], "mask": [False, True, False]}),
        ("masked first row, two later rows", True,
         {"rows": [[1, 2], [3, 4], [5, 6]], "mask": [True, False, False]}),
        ("masked middle row, longer lists", True,
         {"rows": [[10, 20, 30], [40, 50, 60], [70, 80, 90]], "mask": [False, True, False]}),
        ("no row masked", False,
         {"rows": [[1, 2], [3, 4], [5, 6]], "mask": [False, False, False]}),
        ("all rows masked", False,
         {"rows": [[1, 2], [3, 4], [5, 6]], "mask": [True, True, True]}),
        ("masked row replaced by an empty list instead of None", False,
         {"rows": [[1, 2], [3, 4], [5, 6]], "mask": [False, True, False], "fill": []}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"id": list(range(len(p["rows"]))), "v": p["rows"]})
    mask = pl.Series(p["mask"])
    if "fill" in p:
        out = df.with_columns(
            pl.when(mask).then(pl.lit(p["fill"], dtype=pl.List(pl.Int64)))
            .otherwise(pl.col("v")).alias("v")
        )
    else:
        out = df.with_columns(
            pl.when(mask).then(None).otherwise(pl.col("v")).alias("v")
        )
    text = out.write_ndjson()
    return [json.loads(line)["v"] for line in text.strip().split("\n")]


def expected(p):
    # The DataFrame holds, for each row, the list in "rows" unless the mask is True, in
    # which case the when/then expression yields null (or the explicit fill value).
    # write_ndjson must serialize exactly the values present in the DataFrame: a masked
    # row comes out as None (or the fill), and every unmasked row keeps its own list.
    fill = p.get("fill", None)
    return [fill if m else r for r, m in zip(p["rows"], p["mask"])]
