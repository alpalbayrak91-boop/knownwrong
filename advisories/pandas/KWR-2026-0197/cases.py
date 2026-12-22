"""pandas GroupBy.rank on nullable dtypes ignores na_option='top'/'bottom' and returns NA."""


def cases():
    return [
        ("Float64, na_option bottom", True,
         {"values": [None, 2.0, 1.0], "dtype": "Float64", "na_option": "bottom"}),
        ("Float64, na_option top", True,
         {"values": [None, 2.0, 1.0], "dtype": "Float64", "na_option": "top"}),
        ("Int64, na_option bottom", True,
         {"values": [None, 5, 3], "dtype": "Int64", "na_option": "bottom"}),
        ("Float64, na_option keep (NA is correct)", False,
         {"values": [None, 2.0, 1.0], "dtype": "Float64", "na_option": "keep"}),
        ("float64 numpy dtype, na_option bottom", False,
         {"values": [None, 2.0, 1.0], "dtype": "float64", "na_option": "bottom"}),
        ("Float64 without missing values, na_option bottom", False,
         {"values": [2.0, 1.0, 3.0], "dtype": "Float64", "na_option": "bottom"}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame({"x": pd.Series(p["values"], dtype=p["dtype"])})
    res = df.groupby("x", dropna=False)["x"].rank(
        method="min", na_option=p["na_option"]
    )
    # Represent missing ranks by a plain string so the result is plain Python data.
    return ["NA" if pd.isna(v) else float(v) for v in res.tolist()]


def expected(p):
    # groupby("x", dropna=False) creates one group per distinct nonmissing value
    # and one group for missing values. These cases have unique nonmissing values
    # and at most one missing value, so every group contains exactly one row and
    # method="min" gives its row rank 1.
    #
    # The documented na_option rule is that "keep" leaves NaN values in place,
    # whereas "top" and "bottom" include them in the ranking. Thus even the
    # singleton missing-value group receives rank 1 for either of those options.
    out = []
    for value in p["values"]:
        if value is None and p["na_option"] == "keep":
            out.append("NA")
        else:
            out.append(1.0)
    return out
