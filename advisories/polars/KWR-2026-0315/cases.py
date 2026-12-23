"""Streaming CSV scans with a row index duplicate the index and mislabel CSV values."""


def cases():
    return [
        ("two columns, with_row_index, streaming", True,
         {"csv": "A,B\n1,2\n4,5\n", "index": "internal_index",
          "engine": "streaming"}),
        ("three columns, with_row_index, streaming", True,
         {"csv": "A,B,C\n1,2,3\n4,5,6\n7,8,9\n", "index": "idx",
          "engine": "streaming"}),
        ("row_index_name scan argument, streaming", True,
         {"csv": "A,B\n10,20\n30,40\n", "index": "rid",
          "engine": "streaming", "via_scan": True}),
        ("same with_row_index scan, in-memory", False,
         {"csv": "A,B\n1,2\n4,5\n", "index": "internal_index",
          "engine": "in-memory"}),
        ("same row_index_name scan, in-memory", False,
         {"csv": "A,B\n10,20\n30,40\n", "index": "rid",
          "engine": "in-memory", "via_scan": True}),
        ("streaming scan without a row index", False,
         {"csv": "A,B,C\n1,2,3\n4,5,6\n", "index": None,
          "engine": "streaming"}),
    ]


def observed(p):
    import inspect
    import os
    import tempfile

    import polars as pl

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "data.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write(p["csv"])

        if p.get("via_scan"):
            lf = pl.scan_csv(path, row_index_name=p["index"])
        else:
            lf = pl.scan_csv(path)
            if p["index"] is not None:
                lf = lf.with_row_index(p["index"])

        if p["engine"] == "streaming":
            # Prefer the explicit streaming keyword when available. The affected
            # release also has an engine argument, but does not accept
            # engine="streaming"; newer releases may expose only that spelling.
            parameters = inspect.signature(lf.collect).parameters
            if "streaming" in parameters:
                df = lf.collect(streaming=True)
            else:
                df = lf.collect(engine="streaming")
        else:
            df = lf.collect()

        return {
            "columns": list(df.columns),
            "rows": [list(row) for row in df.rows()],
        }


def expected(p):
    # The documented rule is "Add a row index as the first column in the
    # LazyFrame", with offset defaulting to zero; row_index_name requests that
    # index during scanning. The execution engine must not change the result.
    lines = p["csv"].splitlines()
    columns = lines[0].split(",")
    rows = [[int(value) for value in line.split(",")] for line in lines[1:]]
    if p["index"] is not None:
        columns = [p["index"]] + columns
        rows = [[i] + row for i, row in enumerate(rows)]
    return {"columns": columns, "rows": rows}
