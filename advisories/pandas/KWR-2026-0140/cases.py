"""pandas.DataFrame.shift(axis=1) shifts each internal block independently on a
multi-block frame built with pd.concat(..., axis=1) (pandas 1.1.0, GH#35488)."""


def cases():
    return [
        ("concat 3+2 cols, shift 2", True,
         {"blocks": [[[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10]]], "periods": 2}),
        ("concat 2+2 cols, shift 1", True,
         {"blocks": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "periods": 1}),
        ("concat 2+3 cols, shift -1", True,
         {"blocks": [[[1, 2], [3, 4]], [[5, 6, 7], [8, 9, 10]]], "periods": -1}),
        ("single block, shift 2", False,
         {"blocks": [[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]], "periods": 2}),
        ("concat 3+2 cols, shift 0", False,
         {"blocks": [[[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10]]], "periods": 0}),
        ("concat 2+2 cols, shift 1 along axis 0", False,
         {"blocks": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "periods": 1, "axis": 0}),
        ("concat 2+2 cols, shift 4 (whole frame)", False,
         {"blocks": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "periods": 4}),
    ]


def observed(p):
    import pandas as pd
    frames = [pd.DataFrame(b) for b in p["blocks"]]
    df = pd.concat(frames, axis=1)
    axis = p.get("axis", 1)
    out = df.shift(p["periods"], axis=axis)
    # NaN -> None so the payload stays plain Python data
    return [[None if v != v else int(v) for v in row] for row in out.values.tolist()]


def expected(p):
    # Documented rule: shift(periods, axis=1) moves each column's values `periods`
    # positions to the right (negative: to the left) within the same row, filling the
    # vacated positions with NaN. Columns are independent, so the internal block
    # layout must not matter: the result is the same as shifting the concatenated
    # column list as one array.
    rows = []
    for block in p["blocks"]:
        for i, row in enumerate(block):
            if i == len(rows):
                rows.append([])
            rows[i].extend(row)
    ncols = len(rows[0])
    n = p["periods"]
    axis = p.get("axis", 1)
    if axis == 0:
        # shift down the rows: row i takes row i - n, missing rows become NaN
        out = []
        for i in range(len(rows)):
            src = i - n
            out.append(list(rows[src]) if 0 <= src < len(rows) else [None] * ncols)
        return out
    out = []
    for row in rows:
        new = [None] * ncols
        for j in range(ncols):
            src = j - n
            if 0 <= src < ncols:
                new[j] = row[src]
        out.append(new)
    return out
