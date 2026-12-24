"""pivot_table and crosstab drop NA group subtotals in margins when dropna=False."""


def cases():
    return [
        ("pivot_table sum, NA in columns", True,
         {"fn": "pivot_table", "rows": [["a", "x", 1], ["b", None, 2], ["b", None, 3]],
          "aggfunc": "sum", "dropna": False, "margins": True}),
        ("pivot_table count, NA in index", True,
         {"fn": "df_pivot_table", "rows": [["a", "x", 1], [None, "x", 2], [None, "y", 3]],
          "aggfunc": "count", "dropna": False, "margins": True}),
        ("crosstab count, NA in columns", True,
         {"fn": "crosstab", "rows": [["a", "x", 1], ["b", None, 2], ["b", None, 3]],
          "aggfunc": None, "dropna": False, "margins": True}),
        ("crosstab sum, NA in both", True,
         {"fn": "crosstab", "rows": [["a", "x", 1], [None, None, 2], ["b", None, 3]],
          "aggfunc": "sum", "dropna": False, "margins": True}),
        ("pivot_table sum, no NA", False,
         {"fn": "pivot_table", "rows": [["a", "x", 1], ["b", "y", 2], ["b", "y", 3]],
          "aggfunc": "sum", "dropna": False, "margins": True}),
        ("pivot_table sum, NA with dropna=True", False,
         {"fn": "pivot_table", "rows": [["a", "x", 1], ["b", None, 2], ["b", None, 3]],
          "aggfunc": "sum", "dropna": True, "margins": True}),
        ("crosstab NA with margins=False", False,
         {"fn": "crosstab", "rows": [["a", "x", 1], ["b", None, 2]],
          "aggfunc": None, "dropna": False, "margins": False}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame(p["rows"], columns=["g1", "g2", "v"])
    fn = p.get("fn", "pivot_table")
    aggfunc = p.get("aggfunc", "sum")
    dropna = p.get("dropna", False)
    margins = p.get("margins", True)
    if fn == "crosstab":
        table = pd.crosstab(
            df["g1"], df["g2"],
            values=df["v"] if aggfunc is not None else None,
            aggfunc=aggfunc,
            dropna=dropna,
            margins=margins,
        )
    elif fn == "df_pivot_table":
        table = df.pivot_table(
            index="g1", columns="g2", values="v",
            aggfunc=aggfunc, dropna=dropna, margins=margins,
        )
    else:
        table = pd.pivot_table(
            df, index="g1", columns="g2", values="v",
            aggfunc=aggfunc, dropna=dropna, margins=margins,
        )
    return [
        [None if pd.isna(x) else round(float(x), 8) for x in row]
        for row in table.to_numpy().tolist()
    ]


def _agg(vals, aggfunc, fill_zero=False):
    if not vals:
        return 0.0 if fill_zero else None
    if aggfunc is None or aggfunc == "count":
        return float(len(vals))
    if aggfunc == "sum":
        return float(sum(vals))
    if aggfunc == "mean":
        return round(sum(vals) / len(vals), 8)
    if aggfunc == "max":
        return float(max(vals))
    if aggfunc == "min":
        return float(min(vals))
    raise ValueError(aggfunc)


def expected(p):
    fn = p.get("fn", "pivot_table")
    aggfunc = p.get("aggfunc", "sum")
    dropna = p.get("dropna", False)
    margins = p.get("margins", True)
    rows = p["rows"]
    if dropna:
        rows = [r for r in rows if r[0] is not None and r[1] is not None]
    if not rows:
        return []
    r_labels = sorted({r[0] for r in rows if r[0] is not None})
    if any(r[0] is None for r in rows):
        r_labels.append(None)
    c_labels = sorted({r[1] for r in rows if r[1] is not None})
    if any(r[1] is None for r in rows):
        c_labels.append(None)

    fill_zero = fn == "crosstab" and aggfunc is None
    matrix = []
    for rl in r_labels:
        row_out = []
        for cl in c_labels:
            vals = [r[2] for r in rows if r[0] == rl and r[1] == cl]
            row_out.append(_agg(vals, aggfunc, fill_zero=fill_zero))
        if margins:
            row_vals = [r[2] for r in rows if r[0] == rl]
            row_out.append(_agg(row_vals, aggfunc, fill_zero=fill_zero))
        matrix.append(row_out)

    if margins:
        all_row = []
        for cl in c_labels:
            col_vals = [r[2] for r in rows if r[1] == cl]
            all_row.append(_agg(col_vals, aggfunc, fill_zero=fill_zero))
        all_row.append(_agg([r[2] for r in rows], aggfunc, fill_zero=fill_zero))
        matrix.append(all_row)

    return matrix
