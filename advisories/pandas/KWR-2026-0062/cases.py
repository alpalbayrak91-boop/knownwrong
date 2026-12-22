"""pandas.read_clipboard() loses the leading tab representing an empty first Excel cell."""


def cases():
    return [
        ("empty first cell in a middle data row", True,
         {"text": "col1\tcol2\none\tred\n\tblue\ntwo\tgreen\n", "sep": None}),
        ("empty first cell in the first data row", True,
         {"text": "a\tb\n\tx\none\ty\n", "sep": None}),
        ("empty first cell with three columns", True,
         {"text": "a\tb\tc\none\ttwo\tthree\n\tfive\tsix\n", "sep": None}),
        ("no empty first cell", False,
         {"text": "col1\tcol2\none\tred\ntwo\tblue\n", "sep": None}),
        ("empty second cell only", False,
         {"text": "col1\tcol2\none\tred\ntwo\t\n", "sep": None}),
        ("same leading empty cell but separator specified", False,
         {"text": "col1\tcol2\none\tred\n\tblue\ntwo\tgreen\n", "sep": "\t"}),
    ]


def observed(p):
    import pandas as pd
    from unittest.mock import patch

    kwargs = {} if p["sep"] is None else {"sep": p["sep"]}
    # Supply deterministic clipboard text while exercising read_clipboard itself.
    with patch("pandas.io.clipboard.clipboard_get", return_value=p["text"]):
        df = pd.read_clipboard(**kwargs)
    return [
        [None if pd.isna(value) else str(value) for value in row]
        for row in df.values.tolist()
    ]


def expected(p):
    # The documented rule is "Read text from clipboard and pass to read_csv".
    # This is Excel tab-separated text, so every tab delimits a cell; splitting
    # without stripping preserves an empty first cell, which is a missing value.
    return [
        [None if cell == "" else cell for cell in line.split("\t")]
        for line in p["text"].splitlines()[1:]
    ]
