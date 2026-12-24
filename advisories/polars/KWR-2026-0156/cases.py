"""polars write_ndjson and write_json write masked-out list elements into later non-null rows."""
import json


def cases():
    return [
        ("write_ndjson masked middle row", True,
         {"op": "write_ndjson", "rows": [[1, 2], [3, 4], [5, 6]], "mask": [False, True, False], "direct": False}),
        ("write_json masked first row", True,
         {"op": "write_json", "rows": [[1, 2], [3, 4], [5, 6]], "mask": [True, False, False], "direct": False}),
        ("write_ndjson masked string list", True,
         {"op": "write_ndjson", "rows": [["a", "b"], ["c", "d"], ["e", "f"]], "mask": [False, True, False], "direct": False}),
        ("no row masked", False,
         {"op": "write_ndjson", "rows": [[1, 2], [3, 4], [5, 6]], "mask": [False, False, False], "direct": False}),
        ("masked row is last", False,
         {"op": "write_ndjson", "rows": [[1, 2], [3, 4], [5, 6]], "mask": [False, False, True], "direct": False}),
        ("masked row had empty list", False,
         {"op": "write_ndjson", "rows": [[1, 2], [], [5, 6]], "mask": [False, True, False], "direct": False}),
        ("masked identical elements match shifted row", False,
         {"op": "write_ndjson", "rows": [[1, 1], [1]], "mask": [True, False], "direct": False}),
        ("direct None literal has no hidden child values", False,
         {"op": "write_ndjson", "rows": [[1, 2], [3, 4], [5, 6]], "mask": [False, True, False], "direct": True}),
    ]


def _make_df(p):
    import polars as pl

    if p["direct"]:
        vals = [None if m else r for r, m in zip(p["rows"], p["mask"])]
        if len(vals) == 0:
            return pl.DataFrame({"id": pl.Series([], dtype=pl.Int64), "v": pl.Series([], dtype=pl.List(pl.Int64))})
        return pl.DataFrame({"id": list(range(len(vals))), "v": vals})
    if len(p["rows"]) == 0:
        df = pl.DataFrame({"id": pl.Series([], dtype=pl.Int64), "v": pl.Series([], dtype=pl.List(pl.Int64))})
        mask = pl.Series(p["mask"], dtype=pl.Boolean)
    else:
        df = pl.DataFrame({"id": list(range(len(p["rows"]))), "v": p["rows"]})
        mask = pl.Series(p["mask"], dtype=pl.Boolean)
    return df.with_columns(pl.when(mask).then(None).otherwise(pl.col("v")).alias("v"))


def observed(p):
    out = _make_df(p)
    if p["op"] == "write_json":
        return [row["v"] for row in json.loads(out.write_json())]
    text = out.write_ndjson()
    if not text.strip():
        return []
    return [json.loads(line)["v"] for line in text.strip().split("\n")]


def expected(p):
    return [None if m else r for r, m in zip(p["rows"], p["mask"])]
