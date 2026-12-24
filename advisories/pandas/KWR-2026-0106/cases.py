"""Python CSV parser skips decimal/thousands conversion when usecols and parse_dates collide on column index."""


def cases():
    return [
        ("negative decimal comma with names and header=None", True,
         {"text": '"dump","-9,1",20101010', "func": "read_csv", "has_header": False,
          "names": ["c0", "c1", "c2"], "usecols": ["c1", "c2"], "parse_dates": ["c2"],
          "decimal": ",", "thousands": None, "value_col": "c1"}),
        ("thousands='.' silently off by 1000x with header row", True,
         {"text": 'c0,c1,c2\n"dump","1.234",20101010', "func": "read_csv", "has_header": True,
          "names": ["c0", "c1", "c2"], "usecols": ["c1", "c2"], "parse_dates": ["c2"],
          "decimal": ".", "thousands": ".", "value_col": "c1"}),
        ("read_table with decimal comma and 5 columns colliding at index 2", True,
         {"text": "c0\tc1\tc2\tc3\tc4\na\tb\t-9,1\td\t20101010", "func": "read_table", "has_header": True,
          "names": ["c0", "c1", "c2", "c3", "c4"], "usecols": ["c2", "c3", "c4"], "parse_dates": ["c4"],
          "decimal": ",", "thousands": None, "value_col": "c2"}),
        ("thousands=',' with dict parse_dates", True,
         {"text": 'c0,c1,c2\n"dump","2,500",20200101', "func": "read_csv", "has_header": True,
          "names": ["c0", "c1", "c2"], "usecols": ["c1", "c2"], "parse_dates": {"dt": ["c2"]},
          "decimal": ".", "thousands": ",", "value_col": "c1"}),
        ("no index collision: 2 dropped cols before value col", False,
         {"text": 'c0,c1,c2,c3\n"a","b","-9,1",20101010', "func": "read_csv", "has_header": True,
          "names": ["c0", "c1", "c2", "c3"], "usecols": ["c2", "c3"], "parse_dates": ["c3"],
          "decimal": ",", "thousands": None, "value_col": "c2"}),
        ("same selection without parse_dates", False,
         {"text": '"dump","-9,1",20101010', "func": "read_csv", "has_header": False,
          "names": ["c0", "c1", "c2"], "usecols": ["c1", "c2"], "parse_dates": None,
          "decimal": ",", "thousands": None, "value_col": "c1"}),
        ("parse_dates without usecols", False,
         {"text": '"dump","-9,1",20101010', "func": "read_csv", "has_header": False,
          "names": ["c0", "c1", "c2"], "usecols": None, "parse_dates": ["c2"],
          "decimal": ",", "thousands": None, "value_col": "c1"}),
        ("default decimal point and no thousands", False,
         {"text": '"dump","-9.1",20101010', "func": "read_csv", "has_header": False,
          "names": ["c0", "c1", "c2"], "usecols": ["c1", "c2"], "parse_dates": ["c2"],
          "decimal": ".", "thousands": None, "value_col": "c1"}),
    ]


def observed(p):
    import io
    import pandas as pd

    kwargs = {
        "engine": "python",
        "decimal": p["decimal"],
    }
    if p["thousands"] is not None:
        kwargs["thousands"] = p["thousands"]
    if not p["has_header"]:
        kwargs["names"] = p["names"]
        kwargs["header"] = None
    if p["usecols"] is not None:
        kwargs["usecols"] = p["usecols"]
    if p["parse_dates"] is not None:
        kwargs["parse_dates"] = p["parse_dates"]

    fn = getattr(pd, p["func"])
    df = fn(io.StringIO(p["text"]), **kwargs)
    val = df[p["value_col"]].tolist()[0]
    return val if isinstance(val, str) else round(float(val), 6)


def expected(p):
    import csv
    import io

    delim = "\t" if p["func"] == "read_table" else ","
    rows = list(csv.reader(io.StringIO(p["text"]), delimiter=delim))
    data_row = rows[1] if p["has_header"] else rows[0]
    raw = dict(zip(p["names"], data_row))[p["value_col"]]
    if p["thousands"] is not None:
        raw = raw.replace(p["thousands"], "")
    if p["decimal"] != ".":
        raw = raw.replace(p["decimal"], ".")
    return round(float(raw), 6)
