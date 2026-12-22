"""The python CSV parser skips decimal conversion when usecols and parse_dates shift positions."""


def cases():
    return [
        ("negative decimal comma", True,
         {"text": '"dump","-9,1",20101010',
          "names": ["col", "col1", "col2"],
          "usecols": ["col1", "col2"], "parse_dates": ["col2"],
          "decimal": ",", "value_col": "col1"}),
        ("positive decimal comma", True,
         {"text": '"a","1,25",20200101',
          "names": ["c0", "c1", "c2"],
          "usecols": ["c1", "c2"], "parse_dates": ["c2"],
          "decimal": ",", "value_col": "c1"}),
        ("fractional negative decimal comma", True,
         {"text": '"x","-0,75",19991231',
          "names": ["c0", "c1", "c2"],
          "usecols": ["c1", "c2"], "parse_dates": ["c2"],
          "decimal": ",", "value_col": "c1"}),
        ("same selection without parse_dates", False,
         {"text": '"dump","-9,1",20101010',
          "names": ["col", "col1", "col2"],
          "usecols": ["col1", "col2"], "parse_dates": None,
          "decimal": ",", "value_col": "col1"}),
        ("parse_dates without usecols", False,
         {"text": '"dump","-9,1",20101010',
          "names": ["col", "col1", "col2"],
          "usecols": None, "parse_dates": ["col2"],
          "decimal": ",", "value_col": "col1"}),
        ("same options with the default decimal point", False,
         {"text": '"dump","-9.1",20101010',
          "names": ["col", "col1", "col2"],
          "usecols": ["col1", "col2"], "parse_dates": ["col2"],
          "decimal": ".", "value_col": "col1"}),
    ]


def observed(p):
    import io
    import pandas as pd

    kwargs = {
        "names": p["names"],
        "header": None,
        "decimal": p["decimal"],
        "engine": "python",
    }
    if p["usecols"] is not None:
        kwargs["usecols"] = p["usecols"]
    if p["parse_dates"] is not None:
        kwargs["parse_dates"] = p["parse_dates"]

    df = pd.read_csv(io.StringIO(p["text"]), **kwargs)
    # tolist preserves an unconverted string and yields a Python float when
    # decimal conversion and numeric inference succeeded.
    return df[p["value_col"]].tolist()[0]


def expected(p):
    # Parse these single-row CSV inputs directly so a quoted decimal comma is
    # kept inside its field rather than treated as a field separator.
    row = []
    field = ""
    quoted = False
    for char in p["text"]:
        if char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            row.append(field)
            field = ""
        else:
            field += char
    row.append(field)

    raw = dict(zip(p["names"], row))[p["value_col"]]
    # The read_csv documentation defines decimal as the "Character to recognize
    # as decimal point (e.g. use ',' for European data)". The selected field
    # therefore denotes the same float regardless of usecols and parse_dates.
    return float(raw.replace(p["decimal"], "."))
