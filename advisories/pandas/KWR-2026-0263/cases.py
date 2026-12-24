"""read_csv and read_table with engine='pyarrow' round large nullable 64-bit integers when a value is missing."""


def cases():
    return [
        ("read_csv, pyarrow, Int64, missing value, ids above 2**53", True,
         {"func": "read_csv", "sep": ",", "engine": "pyarrow", "dtype": "Int64", "dtype_form": "dict",
          "dtype_backend": None, "values": [9007199254740993, None, 9007199254740995]}),
        ("read_csv, pyarrow, UInt64, missing value, ids above 2**54", True,
         {"func": "read_csv", "sep": ",", "engine": "pyarrow", "dtype": "UInt64", "dtype_form": "dict",
          "dtype_backend": None, "values": [18014398509481985, None, 18014398509481987]}),
        ("read_table, pyarrow, Int64, issue data ID_DEAL", True,
         {"func": "read_table", "sep": "\t", "engine": "pyarrow", "dtype": "Int64", "dtype_form": "dict",
          "dtype_backend": None, "values": [2023552585717263361, None, 2023552585717263363]}),
        ("read_csv, pyarrow, no missing value, large ids", False,
         {"func": "read_csv", "sep": ",", "engine": "pyarrow", "dtype": "Int64", "dtype_form": "dict",
          "dtype_backend": None, "values": [9007199254740993, 9007199254740995]}),
        ("read_csv, pyarrow, missing value, small ids", False,
         {"func": "read_csv", "sep": ",", "engine": "pyarrow", "dtype": "Int64", "dtype_form": "dict",
          "dtype_backend": None, "values": [123456789, None, 987654321]}),
        ("read_csv, pyarrow, missing value, float64-exact large ids", False,
         {"func": "read_csv", "sep": ",", "engine": "pyarrow", "dtype": "Int64", "dtype_form": "dict",
          "dtype_backend": None, "values": [9007199254740994, None, 9007199254740996]}),
    ]


def _make_text(p):
    sep = p.get("sep", "\t" if p.get("func") == "read_table" else ",")
    if p.get("dtype_form") == "scalar":
        lines = ["id"]
        for v in p["values"]:
            lines.append("NA" if v is None else str(v))
        return "\n".join(lines) + "\n"
    lines = ["id" + sep + "label"]
    for i, v in enumerate(p["values"]):
        lines.append(("" if v is None else str(v)) + sep + "r%d" % i)
    return "\n".join(lines) + "\n"


def observed(p):
    from io import StringIO
    import pandas as pd

    fn = getattr(pd, p.get("func", "read_csv"))
    dtype = p["dtype"] if p.get("dtype_form") == "scalar" else {"id": p["dtype"]}
    kw = {"engine": p["engine"], "dtype": dtype}
    if p.get("dtype_backend") is not None:
        kw["dtype_backend"] = p["dtype_backend"]
    df = fn(StringIO(_make_text(p)), **kw)
    return [None if pd.isna(v) else int(v) for v in df["id"].tolist()]


def expected(p):
    # Every value in p["values"] is either None (missing) or an exact integer within the
    # requested 64-bit integer dtype's range, so the parsed column must preserve them verbatim.
    return list(p["values"])
