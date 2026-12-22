"""pandas.DataFrame.join turns MultiIndex columns with '' level values into slice objects on Python 3.12."""


def cases():
    return [
        ("join, both level-1 labels empty", True,
         {"left": [["A", ""]], "right": [["B", ""]], "index": ["x", "y", "z"]}),
        ("join, two left columns, empty labels", True,
         {"left": [["A", ""], ["C", ""]], "right": [["B", ""]], "index": ["x", "y"]}),
        ("join, empty level-1 label on right only", True,
         {"left": [["A", "a"]], "right": [["B", ""]], "index": ["x", "y"]}),
        ("join, non-empty level-1 labels", False,
         {"left": [["A", "a"]], "right": [["B", "b"]], "index": ["x", "y", "z"]}),
        ("join, non-empty level-0 labels", False,
         {"left": [["A", "a"]], "right": [["B", "a"]], "index": ["x", "y"]}),
        ("join, plain string columns", False,
         {"left": ["A"], "right": ["B"], "index": ["x", "y", "z"]}),
    ]


def observed(p):
    import pandas as pd
    left_cols = [tuple(c) for c in p["left"]]
    right_cols = [tuple(c) for c in p["right"]]
    df1 = pd.DataFrame({c: list(range(1, len(p["index"]) + 1)) for c in left_cols},
                       index=p["index"])
    df2 = pd.DataFrame({c: list(range(11, 11 + len(p["index"]))) for c in right_cols},
                       index=p["index"])
    if len(left_cols[0]) == 1:
        df1.columns = [c[0] for c in left_cols]
        df2.columns = [c[0] for c in right_cols]
    joined = df1.join(df2)
    # Report the column labels as plain strings so slice objects are visible.
    return [str(c) for c in joined.columns]


def expected(p):
    # DataFrame.join concatenates the columns of the right frame after those of the left
    # frame, keeping their labels unchanged (documented behaviour of DataFrame.join).
    left = [tuple(c) for c in p["left"]]
    right = [tuple(c) for c in p["right"]]
    if len(left[0]) == 1:
        return [c[0] for c in left] + [c[0] for c in right]
    return [str(c) for c in left] + [str(c) for c in right]
