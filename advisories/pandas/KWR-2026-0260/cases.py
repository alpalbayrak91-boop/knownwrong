"""DataFrame.compare, where, and mask mishandle nullable extension dtypes paired with NumPy dtypes."""


def cases():
    return [
        ("compare float64 self, Int64 other, keep_shape=True", True,
         {"op": "compare", "self": [4, 4, 4], "other": [1, 2, 3],
          "self_dtype": "float64", "other_dtype": "Int64", "keep_shape": True, "keep_equal": False}),
        ("compare Int64 self, float64 other, keep_shape=False", True,
         {"op": "compare", "self": [1, 2, 3], "other": [4, 4, 4],
          "self_dtype": "Int64", "other_dtype": "float64", "keep_shape": False, "keep_equal": False}),
        ("compare int64 vs Int64, with NA", True,
         {"op": "compare", "self": [4, 4, 4], "other": [1, None, 3],
          "self_dtype": "int64", "other_dtype": "Int64", "keep_shape": True, "keep_equal": False}),
        ("compare bool vs boolean", True,
         {"op": "compare", "self": [True, False], "other": [False, False],
          "self_dtype": "bool", "other_dtype": "boolean", "keep_shape": True, "keep_equal": False}),
        ("where float64 with nullable boolean cond", True,
         {"op": "where", "values": [1.0, 2.0, 3.0], "dtype": "float64",
          "cond": [True, False, True], "cond_dtype": "boolean", "other": None}),
        ("mask int64 with nullable boolean cond", True,
         {"op": "mask", "values": [1, 2, 3], "dtype": "int64",
          "cond": [True, None, False], "cond_dtype": "boolean", "other": -1}),
        ("compare both float64", False,
         {"op": "compare", "self": [4, 4, 4], "other": [1, 2, 3],
          "self_dtype": "float64", "other_dtype": "float64", "keep_shape": True, "keep_equal": False}),
        ("compare both Int64", False,
         {"op": "compare", "self": [4, 4, 4], "other": [1, 4, 3],
          "self_dtype": "Int64", "other_dtype": "Int64", "keep_shape": True, "keep_equal": False}),
        ("compare keep_equal=True", False,
         {"op": "compare", "self": [4, 4, 4], "other": [1, 4, 3],
          "self_dtype": "float64", "other_dtype": "Int64", "keep_shape": True, "keep_equal": True}),
        ("compare mixed dtypes all equal", False,
         {"op": "compare", "self": [1, 2, 3], "other": [1, 2, 3],
          "self_dtype": "float64", "other_dtype": "Int64", "keep_shape": True, "keep_equal": False}),
        ("where float64 with numpy bool cond", False,
         {"op": "where", "values": [1.0, 2.0, 3.0], "dtype": "float64",
          "cond": [True, False, True], "cond_dtype": "bool", "other": None}),
        ("mask Int64 with nullable boolean cond", False,
         {"op": "mask", "values": [1, 2, 3], "dtype": "Int64",
          "cond": [True, False, True], "cond_dtype": "boolean", "other": -1}),
    ]


def _fmt(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return str(value)


def observed(p):
    import pandas as pd

    def norm(v):
        if pd.isna(v):
            return None
        if isinstance(v, (bool,)):
            return v
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return float(v)
        return str(v)

    op = p["op"]
    if op == "compare":
        left = pd.DataFrame({"a": pd.Series(p["self"], dtype=p["self_dtype"])})
        right = pd.DataFrame({"a": pd.Series(p["other"], dtype=p["other_dtype"])})
        result = left.compare(right, keep_shape=p["keep_shape"], keep_equal=p["keep_equal"])
        out = {}
        for col in result.columns:
            key = "|".join(str(part) for part in col) if isinstance(col, tuple) else str(col)
            out[key] = [norm(v) for v in result[col].tolist()]
        return out

    df = pd.DataFrame({"a": pd.Series(p["values"], dtype=p["dtype"])})
    cond = pd.DataFrame({"a": pd.Series(p["cond"], dtype=p["cond_dtype"])})
    other = float("nan") if p["other"] is None else p["other"]
    result = df.where(cond, other) if op == "where" else df.mask(cond, other)
    return {"a": [norm(v) for v in result["a"].tolist()]}


def expected(p):
    op = p["op"]
    if op == "compare":
        left, right = p["self"], p["other"]
        ea = {"Float64", "Float32", "Int64", "Int32", "boolean", "string"}
        has_ea = p["self_dtype"] in ea or p["other_dtype"] in ea
        different = [
            (False if (x is None or y is None) else (x != y))
            if has_ea
            else (False if (x is None and y is None) else (x != y))
            for x, y in zip(left, right)
        ]
        if p["keep_shape"]:
            rows = list(range(len(left)))
        else:
            rows = [i for i, d in enumerate(different) if d]
            if not any(different):
                return {}
        out = {"a|self": [], "a|other": []}
        for i in rows:
            if different[i] or p["keep_equal"]:
                out["a|self"].append(_fmt(left[i]))
                out["a|other"].append(_fmt(right[i]))
            else:
                out["a|self"].append(None)
                out["a|other"].append(None)
        return out

    values, cond, other = p["values"], p["cond"], p["other"]
    out = []
    for v, c in zip(values, cond):
        keep = (c is True) if op == "where" else (c is False)
        out.append(_fmt(v) if keep else _fmt(other))
    return {"a": out}
