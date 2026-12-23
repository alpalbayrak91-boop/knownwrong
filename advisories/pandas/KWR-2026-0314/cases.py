"""Row-wise rolling sums stopped at dtype-block boundaries in mixed integer/float frames."""


def cases():
    ones = [[1, 1, 1, 1, 1] for _ in range(5)]
    rows = [
        [1, 2, 3, 4, 10],
        [2, 3, 4, 5, 20],
        [3, 4, 5, 6, 30],
        [4, 5, 6, 7, 40],
        [5, 6, 7, 8, 50],
    ]
    wider = [
        [2, 4, 6, 8, 1],
        [3, 6, 9, 12, 2],
        [4, 8, 12, 16, 3],
        [5, 10, 15, 20, 4],
    ]
    return [
        ("mixed blocks, ones, row window 2", True,
         {"rows": ones, "dtype": "mixed", "axis": 1, "window": 2}),
        ("mixed blocks, unequal values, row window 2", True,
         {"rows": rows, "dtype": "mixed", "axis": 1, "window": 2}),
        ("mixed blocks, unequal values, row window 3", True,
         {"rows": wider, "dtype": "mixed", "axis": 1, "window": 3}),
        ("one float block with the same rows and window", False,
         {"rows": rows, "dtype": "float", "axis": 1, "window": 2}),
        ("one integer block with the same rows and window", False,
         {"rows": rows, "dtype": "int", "axis": 1, "window": 2}),
        ("mixed blocks but rolling down rows", False,
         {"rows": rows, "dtype": "mixed", "axis": 0, "window": 2}),
        ("mixed blocks but window 1", False,
         {"rows": rows, "dtype": "mixed", "axis": 1, "window": 1}),
    ]


def observed(p):
    import inspect
    import pandas as pd

    df = pd.DataFrame(p["rows"], columns=list("abcde"))
    if p["dtype"] == "float":
        df = df.astype(float)
    elif p["dtype"] == "mixed":
        # Replacing the last integer column creates a separate float block.
        df["e"] = [float(row[-1]) for row in p["rows"]]

    options = {"window": p["window"], "min_periods": 1}
    if "axis" in inspect.signature(pd.DataFrame.rolling).parameters:
        result = df.rolling(axis=p["axis"], **options).sum()
    elif p["axis"] == 1:
        # Without the axis argument, row-wise rolling is expressed by transposing.
        result = df.T.rolling(**options).sum().T
    else:
        result = df.rolling(**options).sum()
    return result.to_numpy().tolist()


def expected(p):
    # pandas documents window as the "Size of the moving window"; sum adds the
    # observations in that window. min_periods=1 admits initial shorter windows,
    # so position i covers max(0, i-w+1) through i along the requested axis.
    rows = p["rows"]
    w = p["window"]
    answer = []
    for r in range(len(rows)):
        output_row = []
        for c in range(len(rows[r])):
            if p["axis"] == 1:
                values = rows[r][max(0, c - w + 1):c + 1]
            else:
                values = [rows[k][c]
                          for k in range(max(0, r - w + 1), r + 1)]
            output_row.append(float(sum(values)))
        answer.append(output_row)
    return answer
