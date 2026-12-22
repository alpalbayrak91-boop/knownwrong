"""pandas: df.loc[:, all_false_mask] = pd.NA wipes a 1-column Int64 DataFrame."""


def cases():
    return [
        ("Int64, all-False mask, pd.NA", True,
         {"dtype": "Int64", "values": [1, 2, 3], "mask": [False], "value": "NA"}),
        ("Int64, all-False mask, nan", True,
         {"dtype": "Int64", "values": [10, 20, 30], "mask": [False], "value": "nan"}),
        ("Int64, all-False mask, pd.NA, longer", True,
         {"dtype": "Int64", "values": [5, 6, 7, 8], "mask": [False], "value": "NA"}),
        ("int64, all-False mask (NumPy dtype)", False,
         {"dtype": "int64", "values": [1, 2, 3], "mask": [False], "value": "NA"}),
        ("float64, all-False mask (NumPy dtype)", False,
         {"dtype": "float64", "values": [1.0, 2.0, 3.0], "mask": [False], "value": "NA"}),
        ("Int64, 2 columns, all-False mask", False,
         {"dtype": "Int64", "values": [1, 2, 3], "mask": [False, False], "value": "NA"}),
    ]


def observed(p):
    import numpy as np
    import pandas as pd

    ncols = len(p["mask"])
    data = {f"c{i}": p["values"] for i in range(ncols)}
    df = pd.DataFrame(data, dtype=p["dtype"])
    value = pd.NA if p["value"] == "NA" else np.nan
    df.loc[:, np.array(p["mask"], dtype=bool)] = value
    # Strings give a common representation for numeric and missing values.
    return [str(v) for v in df.iloc[:, 0].tolist()]


def expected(p):
    # Documented rule: .loc can "set values for selected labels". Every mask
    # here is all-False, so zero columns are selected and assignment is a no-op.
    # Return the untouched inputs in the same string representation as observed.
    return [str(v) for v in p["values"]]
