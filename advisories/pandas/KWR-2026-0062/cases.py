"""pandas.read_clipboard() strips leading tabs during separator inference and misses index tabs."""


def cases():
    return [
        ("empty first cell in a middle data row", True,
         {"text": "col1\tcol2\none\tred\n\tblue\ntwo\tgreen\n", "sep": None}),
        ("empty first cell with internal space in second cell", True,
         {"text": "city\tstate\none\tNew York\n\tLos Angeles\n", "sep": None}),
        ("leading space before tab on data row", True,
         {"text": "col1\tcol2\none\tred\n \tblue\ntwo\tgreen\n", "sep": None}),
        ("header with leading tab for index column", True,
         {"text": "\tcol1\tcol2\nA\tone\tred\nB\t\tblue\n", "sep": None}),
        ("explicit sep=tab with leading header tab", True,
         {"text": "\tcol1\tcol2\nA\tone\tred\nB\ttwo\tblue\n", "sep": "\t"}),
        ("no empty first cell", False,
         {"text": "col1\tcol2\none\tred\ntwo\tblue\n", "sep": None}),
        ("empty second cell only", False,
         {"text": "col1\tcol2\none\tred\ntwo\t\n", "sep": None}),
        ("empty first cell only on line 11 (outside 10-line sample)", False,
         {"text": "a\tb\n" + "".join(f"r{i}\tv{i}\n" for i in range(1, 10)) + "\tlate\nr10\tv10\n", "sep": None}),
        ("empty first cell with explicit sep=tab and no header tab", False,
         {"text": "col1\tcol2\none\tred\n\tblue\ntwo\tgreen\n", "sep": "\t"}),
    ]


def observed(p):
    import pandas as pd
    from unittest.mock import patch

    kwargs = {} if p["sep"] is None else {"sep": p["sep"]}
    with patch("pandas.io.clipboard.clipboard_get", return_value=p["text"]):
        df = pd.read_clipboard(**kwargs)
    return {
        "columns": [str(c) for c in df.columns.tolist()],
        "index": [str(x) for x in df.index.tolist()],
        "values": [
            [None if pd.isna(value) else str(value) for value in row]
            for row in df.values.tolist()
        ],
    }


def expected(p):
    raw_lines = p["text"].splitlines()
    header_cells = raw_lines[0].split("\t")
    n_idx = 0
    for c in header_cells:
        if c == "":
            n_idx += 1
        else:
            break
    columns = header_cells[n_idx:]
    index = []
    values = []
    for row_i, line in enumerate(raw_lines[1:]):
        cells = line.split("\t")
        if n_idx == 0:
            index.append(str(row_i))
        elif n_idx == 1:
            index.append(cells[0])
        else:
            index.append(str(tuple(cells[:n_idx])))
        values.append([None if cell == "" else cell for cell in cells[n_idx:]])
    return {"columns": columns, "index": index, "values": values}
