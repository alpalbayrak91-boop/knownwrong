"""Row-wise DataFrame EWM silently returns an empty frame for float32 input."""


def cases():
    negative_rows = [
        [-2.0, 0.5, 4.0],
        [1.0, -1.0, 2.0],
        [3.0, 2.0, -3.0],
        [0.0, 4.0, 1.0],
    ]
    return [
        ("float32 row-wise, two rows", True,
         {"data": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
          "dtype": "float32", "axis": 1, "alpha": 0.5}),
        ("float32 row-wise, three rows", True,
         {"data": [[0.0, 1.0, 2.0], [2.0, 0.0, 1.0],
                   [1.0, 3.0, 2.0]],
          "dtype": "float32", "axis": 1, "alpha": 0.5}),
        ("float32 row-wise, negative and fractional values", True,
         {"data": negative_rows, "dtype": "float32",
          "axis": 1, "alpha": 0.5}),
        ("float64 row-wise with the same values is unaffected", False,
         {"data": negative_rows, "dtype": "float64",
          "axis": 1, "alpha": 0.5}),
        ("float32 column-wise is unaffected", False,
         {"data": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
          "dtype": "float32", "axis": 0, "alpha": 0.5}),
        ("float32 column-wise with negative and fractional values", False,
         {"data": [[-2.0, 0.5, 4.0], [1.0, 0.5, 1.0]],
          "dtype": "float32", "axis": 0, "alpha": 0.5}),
    ]


def expected(p):
    # For adjust=True, pandas documents y_t as
    # sum_j (1-alpha)**j * x_(t-j) / sum_j (1-alpha)**j for j = 0..t.
    # num and den are exactly those numerator and denominator sums,
    # updated one observation at a time.
    def smooth(seq, alpha):
        num = 0.0
        den = 0.0
        out = []
        for x in seq:
            num = x + (1.0 - alpha) * num
            den = 1.0 + (1.0 - alpha) * den
            out.append(num / den)
        return out

    data = p["data"]
    alpha = p["alpha"]
    if p["axis"] == 1:
        return [smooth(row, alpha) for row in data]

    columns = [[row[j] for row in data] for j in range(len(data[0]))]
    smoothed = [smooth(col, alpha) for col in columns]
    return [[smoothed[j][i] for j in range(len(columns))]
            for i in range(len(data))]


def observed(p):
    import inspect
    import pandas as pd

    df = pd.DataFrame(p["data"]).astype(p["dtype"])
    kwargs = {"alpha": p["alpha"], "adjust": True}
    if p["axis"] == 0:
        result = df.ewm(**kwargs).mean()
    elif "axis" in inspect.signature(pd.DataFrame.ewm).parameters:
        # This is the affected public call on releases that accept axis.
        result = df.ewm(axis=1, **kwargs).mean()
    else:
        # Where axis has been removed, transposition is the documented
        # public equivalent of row-wise EWM.
        result = df.T.ewm(**kwargs).mean().T
    return result.to_numpy().tolist()
