"""Streaming CSV scans with a row index or selected file path shift values or drop columns."""


def cases():
    return [
        ("two columns, with_row_index, streaming", True,
         {"csv": "A,B\n1,2\n4,5\n", "row_index": "internal_index", "via": "method",
          "offset": 0, "include_file_paths": None, "select": None, "streaming": True}),
        ("row_index_name with offset, streaming", True,
         {"csv": "A,B,C\n1,2,3\n4,5,6\n", "row_index": "rid", "via": "scan",
          "offset": 5, "include_file_paths": None, "select": None, "streaming": True}),
        ("with_row_index and select keeping index, streaming", True,
         {"csv": "A,B,C\n1,2,3\n4,5,6\n7,8,9\n", "row_index": "idx", "via": "method",
          "offset": 0, "include_file_paths": None, "select": ["idx", "A"], "streaming": True}),
        ("include_file_paths with select, streaming", True,
         {"csv": "A,B\n1,2\n4,5\n", "row_index": None, "via": "method",
          "offset": 0, "include_file_paths": "fpath", "select": ["A", "fpath"], "streaming": True}),
        ("same with_row_index scan, in-memory", False,
         {"csv": "A,B\n1,2\n4,5\n", "row_index": "internal_index", "via": "method",
          "offset": 0, "include_file_paths": None, "select": None, "streaming": False}),
        ("with_row_index dropped by select, streaming", False,
         {"csv": "A,B,C\n1,2,3\n4,5,6\n", "row_index": "idx", "via": "method",
          "offset": 0, "include_file_paths": None, "select": ["A", "B"], "streaming": True}),
        ("empty CSV with with_row_index, streaming", False,
         {"csv": "A,B\n", "row_index": "idx", "via": "method",
          "offset": 0, "include_file_paths": None, "select": None, "streaming": True}),
        ("include_file_paths without select, streaming", False,
         {"csv": "A,B\n1,2\n4,5\n", "row_index": None, "via": "method",
          "offset": 0, "include_file_paths": "fpath", "select": None, "streaming": True}),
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

        kw = {}
        if p.get("via") == "scan" and p.get("row_index") is not None:
            kw["row_index_name"] = p["row_index"]
            if p.get("offset", 0) != 0:
                kw["row_index_offset"] = p["offset"]
        if p.get("include_file_paths") is not None:
            kw["include_file_paths"] = p["include_file_paths"]

        lf = pl.scan_csv(path, **kw)
        if p.get("via") != "scan" and p.get("row_index") is not None:
            lf = lf.with_row_index(p["row_index"], offset=p.get("offset", 0))
        if p.get("select") is not None:
            lf = lf.select(p["select"])

        ckw = {}
        if p.get("no_opt"):
            ckw["no_optimization"] = True

        if p["streaming"]:
            parameters = inspect.signature(lf.collect).parameters
            if "streaming" in parameters:
                df = lf.collect(streaming=True, **ckw)
            else:
                df = lf.collect(engine="streaming", **ckw)
        else:
            df = lf.collect(**ckw)

        rows = [["<PATH>" if v == path else v for v in row] for row in df.rows()]
        return {
            "columns": list(df.columns),
            "rows": rows,
        }


def expected(p):
    lines = p["csv"].splitlines()
    columns = lines[0].split(",")
    rows = []
    for line in lines[1:]:
        parsed = []
        for value in line.split(","):
            try:
                parsed.append(int(value))
            except ValueError:
                parsed.append(value)
        rows.append(parsed)
    if p.get("row_index") is not None:
        offset = p.get("offset", 0)
        columns = [p["row_index"]] + columns
        rows = [[offset + i] + row for i, row in enumerate(rows)]
    if p.get("include_file_paths") is not None:
        columns = columns + [p["include_file_paths"]]
        rows = [row + ["<PATH>"] for row in rows]
    if p.get("select") is not None:
        idxs = [columns.index(c) for c in p["select"]]
        columns = list(p["select"])
        rows = [[row[i] for i in idxs] for row in rows]
    return {"columns": columns, "rows": rows}
