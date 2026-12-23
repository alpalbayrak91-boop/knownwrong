"""read_excel must not use the index-names row when forward-filling index values."""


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
    # Rows 0 and 1 are column headers, row 2 contains the index names, and
    # subsequent rows are data. Columns 0 and 1 become the MultiIndex.
    return [
        ("blank below second index name", True, {
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["A", "B", None, None],
                ["x", None, "1", "2"],
                ["y", "b2", "3", "4"],
            ],
            "data_row": 0,
        }),
        ("blank below a different second index name", True, {
            "rows": [
                [None, None, "P", "Q"],
                [None, None, "p", "q"],
                ["Key", "Subkey", None, None],
                ["k1", None, "1", "2"],
                ["k2", "b2", "3", "4"],
            ],
            "data_row": 0,
        }),
        ("several rows with initial second index cells blank", True, {
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["ilvl1", "ilvl2", None, None],
                ["a", None, "10", "20"],
                ["b", None, "30", "40"],
                ["c", "c2", "50", "60"],
            ],
            "data_row": 0,
        }),
        ("second index cell is populated", False, {
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["A", "B", None, None],
                ["x", "b1", "1", "2"],
                ["y", "b2", "3", "4"],
            ],
            "data_row": 0,
        }),
        ("second index name is blank", False, {
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["A", None, None, None],
                ["x", None, "1", "2"],
                ["y", "b2", "3", "4"],
            ],
            "data_row": 0,
        }),
        ("later blank inherits a data value rather than the name", False, {
            "rows": [
                [None, None, "V", "W"],
                [None, None, "v1", "w1"],
                ["A", "B", None, None],
                ["x", "b1", "1", "2"],
                ["y", None, "3", "4"],
            ],
            "data_row": 1,
        }),
    ]


def observed(p):
    import io
    import pandas as pd

    stream = io.BytesIO(_xls(p["rows"]))
    df = pd.read_excel(
        stream, header=[0, 1], index_col=[0, 1], engine="xlrd"
    )
    value = df.index[p["data_row"]][1]
    return None if pd.isna(value) else str(value)


def expected(p):
    # read_excel documents: "Missing values will be forward filled to allow
    # roundtripping with to_excel for merged_cells=True." Only earlier data
    # values can supply that fill; row 2 contains index names, not index data.
    # Thus an initial blank stays missing, while a later blank inherits the
    # most recent non-blank value from the data rows.
    value = None
    for row in p["rows"][3:4 + p["data_row"]]:
        if row[1] is not None:
            value = row[1]
    return value
