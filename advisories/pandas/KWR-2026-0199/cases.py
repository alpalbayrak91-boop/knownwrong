"""pandas: column reindexing after unstack leaves a 2D Period block's values unfiltered."""


def cases():
    return [
        ("period, reindex s2", True,
         {"rows": [[0, "s2", 2022], [0, "s1", 2021]], "cols": ["s2"]}),
        ("period, three source columns, reindex s3", True,
         {"rows": [[0, "s2", 2022], [0, "s1", 2021], [0, "s3", 2023]],
          "cols": ["s3"]}),
        ("period, two rows, reindex s2", True,
         {"rows": [[0, "s2", 2022], [0, "s1", 2021],
                   [1, "s2", 2023], [1, "s1", 2020]],
          "cols": ["s2"]}),
        ("period, only one existing column", False,
         {"rows": [[0, "s2", 2022], [1, "s2", 2023]], "cols": ["s2"]}),
        ("period, reindex absent s3", False,
         {"rows": [[0, "s2", 2022], [0, "s1", 2021]], "cols": ["s3"]}),
        ("string values, reindex s2", False,
         {"rows": [[0, "s2", 2022], [0, "s1", 2021]],
          "cols": ["s2"], "as_str": True}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame(p["rows"], columns=["A", "B", "C"])
    if p.get("as_str"):
        df["C"] = df["C"].astype(str)
    else:
        df["C"] = [pd.Period(y) for y in df["C"]]
    series = df.set_index(["A", "B"])["C"]
    out = series.unstack("B").reindex(p["cols"], axis=1)

    if p.get("as_str"):
        return [[None if v is None or v != v else str(v) for v in row]
                for row in out.values.tolist()]
    return [[None if v is None or v != v else int(v.year) for v in row]
            for row in out.values.tolist()]


def expected(p):
    # Series.unstack is documented to "Unstack, also known as pivot, Series with
    # MultiIndex to produce DataFrame": each cell is C at its (A, B) key.
    # reindex then conforms the columns to the requested labels, filling an
    # absent label with missing. Build that lookup directly from the input.
    a_labels = sorted({r[0] for r in p["rows"]})
    table = {(r[0], r[1]): r[2] for r in p["rows"]}
    out = []
    for a in a_labels:
        row = []
        for col in p["cols"]:
            val = table.get((a, col))
            if val is None:
                row.append(None)
            elif p.get("as_str"):
                row.append(str(val))
            else:
                row.append(int(val))
        out.append(row)
    return out
