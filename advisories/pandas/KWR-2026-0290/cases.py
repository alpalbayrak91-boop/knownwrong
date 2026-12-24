"""read_excel and ExcelFile.parse must not forward-fill the index-names row into leading blank index cells."""


def _xls(rows):
    import io
    import xlwt

    book = xlwt.Workbook()
    sheet = book.add_sheet("Sheet1")
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if value is not None:
                sheet.write(r, c, value)
    stream = io.BytesIO()
    book.save(stream)
    return stream.getvalue()


def cases():
    return [
        ("read_excel: blank below second index name", True, {
            "func": "read_excel",
            "header": [0, 1],
            "index_col": [0, 1],
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["A", "B", None, None],
                ["x", None, 1, 2],
                ["y", "b2", 3, 4],
            ],
        }),
        ("read_excel: blank below first index name", True, {
            "func": "read_excel",
            "header": [0, 1],
            "index_col": [0, 1],
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["Key", "Subkey", None, None],
                [None, "b1", 1, 2],
                ["k2", "b2", 3, 4],
            ],
        }),
        ("ExcelFile.parse: single list index_col with 3-row header", True, {
            "func": "ExcelFile.parse",
            "header": [0, 1, 2],
            "index_col": [0],
            "rows": [
                [None, "T", "U"],
                [None, "V", "W"],
                [None, "v1", "w1"],
                ["ilvl1", None, None],
                [None, 10, 20],
                ["b", 30, 40],
            ],
        }),
        ("first data row index cells all populated", False, {
            "func": "read_excel",
            "header": [0, 1],
            "index_col": [0, 1],
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["A", "B", None, None],
                ["x", "b1", 1, 2],
                ["y", "b2", 3, 4],
            ],
        }),
        ("index name above blank cell is itself blank", False, {
            "func": "read_excel",
            "header": [0, 1],
            "index_col": [0, 1],
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["A", None, None, None],
                ["x", None, 1, 2],
                ["y", "b2", 3, 4],
            ],
        }),
        ("single-row header with list index_col", False, {
            "func": "read_excel",
            "header": 0,
            "index_col": [0, 1],
            "rows": [
                ["A", "B", "V", "W"],
                ["x", None, 1, 2],
                ["y", "b2", 3, 4],
            ],
        }),
    ]


def observed(p):
    import io
    import pandas as pd

    stream = io.BytesIO(_xls(p["rows"]))
    if p.get("func") == "ExcelFile.parse":
        df = pd.ExcelFile(stream, engine="xlrd").parse(header=p["header"], index_col=p["index_col"])
    else:
        df = pd.read_excel(stream, header=p["header"], index_col=p["index_col"], engine="xlrd")
    out = []
    for idx in df.index.tolist():
        if isinstance(idx, tuple):
            out.append([None if pd.isna(v) else str(v) for v in idx])
        else:
            out.append([None if pd.isna(idx) else str(idx)])
    return out


def expected(p):
    # Multi-row headers have an index-names row right below max(header); single headers do not.
    # For list-like index_col, blanks in data rows are forward-filled from earlier data rows only,
    # never from the index-names row. For scalar index_col, no forward-filling occurs.
    header = p["header"]
    index_col = p["index_col"]
    has_names_row = isinstance(header, list) and len(header) > 1
    data_start = (max(header) + 2) if has_names_row else ((max(header) if isinstance(header, list) else header) + 1)
    cols = index_col if isinstance(index_col, list) else [index_col]
    ffill = isinstance(index_col, list)
    last = [None] * len(cols)
    out = []
    for row in p["rows"][data_start:]:
        rec = []
        for j, c in enumerate(cols):
            val = row[c]
            if val is not None:
                val = str(val)
                if ffill:
                    last[j] = val
                rec.append(val)
            else:
                rec.append(last[j] if ffill else None)
        out.append(rec)
    return out
