"""DataFrame.compare blanks the NumPy-dtype side of a NumPy/nullable-extension comparison."""


def cases():
    return [
        ("float64 self, Int64 other, keep_shape", True,
         {"self": [4, 4, 4], "other": [1, 2, 3],
          "self_dtype": "float64", "other_dtype": "Int64", "keep_shape": True}),
        ("float64 self, Int64 other, default shape", True,
         {"self": [4, 4, 4], "other": [1, 2, 3],
          "self_dtype": "float64", "other_dtype": "Int64", "keep_shape": False}),
        ("Int64 self, float64 other, keep_shape", True,
         {"self": [1, 2, 3], "other": [4, 4, 4],
          "self_dtype": "Int64", "other_dtype": "float64", "keep_shape": True}),
        ("int64 self, Int64 other, keep_shape", True,
         {"self": [4, 4, 4], "other": [1, 2, 3],
          "self_dtype": "int64", "other_dtype": "Int64", "keep_shape": True}),
        ("both float64", False,
         {"self": [4, 4, 4], "other": [1, 2, 3],
          "self_dtype": "float64", "other_dtype": "float64", "keep_shape": True}),
        ("both Int64, with one equal row", False,
         {"self": [4, 4, 4], "other": [1, 4, 3],
          "self_dtype": "Int64", "other_dtype": "Int64", "keep_shape": True}),
        ("mixed dtypes but all values equal", False,
         {"self": [1, 2, 3], "other": [1, 2, 3],
          "self_dtype": "float64", "other_dtype": "Int64", "keep_shape": True}),
    ]


def observed(p):
    import pandas as pd
    left = pd.DataFrame({"a": p["self"]}).astype({"a": p["self_dtype"]})
    right = pd.DataFrame({"a": p["other"]}).astype({"a": p["other_dtype"]})
    result = left.compare(right, keep_shape=p["keep_shape"])
    out = {}
    for col in result.columns:
        key = "|".join(str(part) for part in col) if isinstance(col, tuple) else str(col)
        # pd.isna handles both np.nan and pd.NA without asking for pd.NA's truth value.
        out[key] = [None if pd.isna(value) else float(value)
                    for value in result[col].tolist()]
    return out


def expected(p):
    # The documented keep_shape rule is: "If true, all rows and columns are kept.
    # Otherwise, only the ones with different values are kept." With the default
    # keep_equal=False, "equal values are shown as NaNs"; differing positions must
    # contain the corresponding original self and other values.
    left, right = p["self"], p["other"]
    different = [x != y for x, y in zip(left, right)]
    if p["keep_shape"]:
        rows = list(range(len(left)))
    else:
        rows = [i for i, differs in enumerate(different) if differs]
        if not any(different):
            return {}  # the sole, entirely equal column is dropped
    out = {"a|self": [], "a|other": []}
    for i in rows:
        if different[i]:
            out["a|self"].append(float(left[i]))
            out["a|other"].append(float(right[i]))
        else:
            out["a|self"].append(None)
            out["a|other"].append(None)
    return out
