import random

NUMPY_DTYPES = {"float64", "float32", "int64", "int32", "bool", "object"}
EA_DTYPES = {"Float64", "Float32", "Int64", "Int32", "boolean", "string"}


def sample(rng: random.Random):
    op = rng.choice(["compare", "compare", "where", "mask"])
    n = rng.randint(1, 5)
    if op == "compare":
        family = rng.choice(["int", "float", "bool", "str"])
        if family == "int":
            d1, d2 = rng.choice([("int64", "Int64"), ("Int64", "int64"), ("float64", "Int64"), ("Int64", "float64"), ("int64", "int64"), ("Int64", "Int64")])
            vals1 = [rng.randint(0, 3) for _ in range(n)]
            vals2 = [rng.randint(0, 3) for _ in range(n)]
            if d1 == "Int64" and rng.random() < 0.3:
                vals1[rng.randrange(n)] = None
            if d2 == "Int64" and rng.random() < 0.3:
                vals2[rng.randrange(n)] = None
        elif family == "float":
            d1, d2 = rng.choice([("float64", "Float64"), ("Float32", "float32"), ("float64", "float64"), ("Float64", "Float64")])
            vals1 = [float(rng.randint(0, 3)) for _ in range(n)]
            vals2 = [float(rng.randint(0, 3)) for _ in range(n)]
        elif family == "bool":
            d1, d2 = rng.choice([("bool", "boolean"), ("boolean", "bool"), ("bool", "bool"), ("boolean", "boolean")])
            vals1 = [rng.choice([True, False]) for _ in range(n)]
            vals2 = [rng.choice([True, False]) for _ in range(n)]
        else:
            d1, d2 = rng.choice([("object", "string"), ("string", "object"), ("object", "object"), ("string", "string")])
            vals1 = [rng.choice(["a", "b", "c"]) for _ in range(n)]
            vals2 = [rng.choice(["a", "b", "c"]) for _ in range(n)]
        return {
            "op": "compare",
            "self": vals1,
            "other": vals2,
            "self_dtype": d1,
            "other_dtype": d2,
            "keep_shape": rng.choice([True, False]),
            "keep_equal": rng.choice([True, False, False]),
        }

    dtype = rng.choice(["float64", "int64", "Int64", "Float64"])
    cond_dtype = rng.choice(["boolean", "bool"])
    if dtype in ("float64", "Float64"):
        vals = [float(rng.randint(1, 5)) for _ in range(n)]
        other = None
    else:
        vals = [rng.randint(1, 5) for _ in range(n)]
        other = -1
    cond = [rng.choice([True, False]) for _ in range(n)]
    if cond_dtype == "boolean" and rng.random() < 0.3:
        cond[rng.randrange(n)] = None
    return {"op": op, "values": vals, "dtype": dtype, "cond": cond, "cond_dtype": cond_dtype, "other": other}


def applies(p):
    if p["op"] == "compare":
        if p["keep_equal"]:
            return False
        d1, d2 = p["self_dtype"], p["other_dtype"]
        mixed = (d1 in NUMPY_DTYPES and d2 in EA_DTYPES) or (d1 in EA_DTYPES and d2 in NUMPY_DTYPES)
        return mixed and any(x is not None and y is not None and x != y for x, y in zip(p["self"], p["other"]))

    # where / mask
    if p["dtype"] not in NUMPY_DTYPES or p["cond_dtype"] != "boolean":
        return False
    # If every entry would already be replaced by other, replacing all matches the expected value.
    keep_val = True if p["op"] == "where" else False
    return any(c is keep_val and v != p["other"] for v, c in zip(p["values"], p["cond"]))


def workaround(p):
    import pandas as pd

    def fmt(v):
        if pd.isna(v):
            return None
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return float(v)
        return str(v)

    to_ea = {"int64": "Int64", "int32": "Int32", "float64": "Float64", "float32": "Float32", "bool": "boolean", "object": "string"}
    op = p["op"]
    if op == "compare":
        d1 = to_ea.get(p["self_dtype"], p["self_dtype"])
        d2 = to_ea.get(p["other_dtype"], p["other_dtype"])
        left = pd.DataFrame({"a": pd.Series(p["self"], dtype=d1)})
        right = pd.DataFrame({"a": pd.Series(p["other"], dtype=d2)})
        result = left.compare(right, keep_shape=p["keep_shape"], keep_equal=p["keep_equal"])
        out = {}
        for col in result.columns:
            key = "|".join(str(part) for part in col) if isinstance(col, tuple) else str(col)
            out[key] = [fmt(v) for v in result[col].tolist()]
        return out

    df = pd.DataFrame({"a": pd.Series(p["values"], dtype=p["dtype"])})
    cond = pd.DataFrame({"a": pd.Series([False if c is None else c for c in p["cond"]], dtype="bool")})
    if any(c is None for c in p["cond"]):
        # For mask, NA should be treated as True (replace), not False.
        if op == "mask":
            cond = pd.DataFrame({"a": pd.Series([True if c is None else c for c in p["cond"]], dtype="bool")})
    other = float("nan") if p["other"] is None else p["other"]
    result = df.where(cond, other) if op == "where" else df.mask(cond, other)
    return {"a": [fmt(v) for v in result["a"].tolist()]}
