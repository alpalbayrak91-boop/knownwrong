"""pandas.pivot_table leaves the All-row subtotal for an NA column group as NaN when dropna=False."""


def cases():
    return [
        ("count, NA in columns", True,
         {"rows": [["a", "x", 1], ["b", None, 2], ["b", None, 3]], "index": "g1", "columns": "g2",
          "aggfunc": "count", "dropna": False, "margins": True}),
        ("sum, NA in columns", True,
         {"rows": [["a", "x", 1], ["b", None, 2], ["b", None, 3]], "index": "g1", "columns": "g2",
          "aggfunc": "sum", "dropna": False, "margins": True}),
        ("count, NA in columns, three groups", True,
         {"rows": [["a", "x", 1], ["a", "y", 4], ["b", None, 2], ["b", None, 3]], "index": "g1",
          "columns": "g2", "aggfunc": "count", "dropna": False, "margins": True}),
        ("sum, NA in columns, three groups", True,
         {"rows": [["a", "x", 1], ["a", "y", 4], ["b", None, 2], ["b", None, 3]], "index": "g1",
          "columns": "g2", "aggfunc": "sum", "dropna": False, "margins": True}),
        ("count, no NA, dropna=False", False,
         {"rows": [["a", "x", 1], ["b", "y", 2], ["b", "y", 3]], "index": "g1", "columns": "g2",
          "aggfunc": "count", "dropna": False, "margins": True}),
        ("sum, no NA, dropna=False", False,
         {"rows": [["a", "x", 1], ["b", "y", 2], ["b", "y", 3]], "index": "g1", "columns": "g2",
          "aggfunc": "sum", "dropna": False, "margins": True}),
        ("count, NA present but dropna=True", False,
         {"rows": [["a", "x", 1], ["b", None, 2], ["b", None, 3]], "index": "g1", "columns": "g2",
          "aggfunc": "count", "dropna": True, "margins": True}),
        ("sum, NA present but dropna=True", False,
         {"rows": [["a", "x", 1], ["b", None, 2], ["b", None, 3]], "index": "g1", "columns": "g2",
          "aggfunc": "sum", "dropna": True, "margins": True}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame(p["rows"], columns=["g1", "g2", "v"])
    table = pd.pivot_table(df, index=p["index"], columns=p["columns"], values="v",
                           aggfunc=p["aggfunc"], dropna=p["dropna"], margins=p["margins"])
    # The margin row is labelled "All"; return its cells in column order as plain floats.
    row = table.loc["All"]
    return [float(x) for x in row.tolist()]


def expected(p):
    # pivot_table's documented contract: with margins=True the "All" row holds the
    # aggregation of all rows that appear in the table. With dropna=False the NA group
    # is a group of the table, so its rows must be counted in the margin too.
    # With dropna=True the NA rows are dropped from the table, so they are excluded.
    rows = p["rows"]
    if p["dropna"]:
        rows = [r for r in rows if r[0] is not None and r[1] is not None]
    # Column order of the table: the distinct non-NA column labels sorted, then the NA
    # group last (pandas places the NA group at the end of the columns), then the
    # "All" margin column.
    labels = sorted({r[1] for r in rows if r[1] is not None})
    has_na = any(r[1] is None for r in rows)
    order = labels + ([None] if has_na else [])
    out = []
    for lab in order:
        vals = [r[2] for r in rows if r[1] == lab]
        if p["aggfunc"] == "count":
            out.append(float(len(vals)))
        else:  # sum
            out.append(float(sum(vals)))
    # The "All" margin column aggregates every row of the table.
    if p["aggfunc"] == "count":
        out.append(float(len(rows)))
    else:
        out.append(float(sum(r[2] for r in rows)))
    return out
