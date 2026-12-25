import random

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
SIGNED_FLOAT64_SAFE_MAX = (1 << 63) - 513  # float(v) < 2**63; >= 2**63 - 512 raises on cast back to int64


def sample(rng: random.Random):
    func = rng.choice(["read_csv", "read_csv", "read_table"])
    sep = "\t" if func == "read_table" else ","
    engine = rng.choice(["pyarrow", "pyarrow", "pyarrow", "c", "python"])
    if engine == "pyarrow":
        dtype = rng.choice(["Int64", "Int64", "UInt64", "int64[pyarrow]", "uint64[pyarrow]", "Int32"])
        dtype_backend = rng.choice([None, None, None, "numpy_nullable", "pyarrow"])
    else:
        # C and Python engines still round int64[pyarrow]/uint64[pyarrow] on pandas 3.0.0 (separate bug)
        dtype = rng.choice(["Int64", "UInt64", "Int32"])
        dtype_backend = rng.choice([None, "numpy_nullable"])
    dtype_form = rng.choice(["dict", "dict", "scalar"])
    unsigned = dtype in ("UInt64", "uint64[pyarrow]")

    n = rng.randint(1, 5)
    mode = rng.choice(["large_odd", "large_odd", "large_even", "small", "extreme"])
    vals = []
    for _ in range(n):
        if dtype == "Int32":
            v = rng.randint(-10**8, 10**8)
        elif mode == "small":
            v = rng.randint(0 if unsigned else -10**9, 10**9)
        elif mode == "large_even":
            v = (1 << 53) + 2 * rng.randint(0, 1000)
            if not unsigned and rng.random() < 0.4:
                v = -v
        elif mode == "extreme":
            v = rng.choice([INT64_MAX, INT64_MAX - 2] if unsigned else [SIGNED_FLOAT64_SAFE_MAX, INT64_MIN + 1, -(1 << 53) - 1])
        else:
            exp = rng.choice([53, 54, 55, 60])
            base = 1 << exp
            v = base + rng.randint(1, 5000)
            if not unsigned and rng.random() < 0.4:
                v = -v
        vals.append(v)

    if rng.random() < 0.7:
        vals.insert(rng.randrange(len(vals) + 1), None)

    return {
        "func": func,
        "sep": sep,
        "engine": engine,
        "dtype": dtype,
        "dtype_form": dtype_form,
        "dtype_backend": dtype_backend,
        "values": vals,
    }


def applies(p):
    if p["engine"] != "pyarrow":
        return False
    if p.get("dtype_backend") is not None:
        return False
    if p["dtype"] not in ("Int64", "UInt64", "int64[pyarrow]", "uint64[pyarrow]"):
        return False
    if None not in p["values"]:
        return False
    unsigned = p["dtype"] in ("UInt64", "uint64[pyarrow]")
    hi = INT64_MAX if unsigned else SIGNED_FLOAT64_SAFE_MAX
    lo = 0 if unsigned else INT64_MIN
    if any(v is not None and not (lo <= v <= hi) for v in p["values"]):
        return False
    return any(v is not None and int(float(v)) != v for v in p["values"])


def workaround(p):
    from io import StringIO
    import pandas as pd

    sep = p.get("sep", "\t" if p.get("func") == "read_table" else ",")
    if p.get("dtype_form") == "scalar":
        text = "id\n" + "\n".join("NA" if v is None else str(v) for v in p["values"]) + "\n"
        dtype = p["dtype"]
    else:
        text = "id" + sep + "label\n" + "\n".join(
            ("" if v is None else str(v)) + sep + "r%d" % i for i, v in enumerate(p["values"])
        ) + "\n"
        dtype = {"id": p["dtype"]}
    fn = getattr(pd, p.get("func", "read_csv"))
    df = fn(StringIO(text), engine="pyarrow", dtype=dtype, dtype_backend="numpy_nullable")
    return [None if pd.isna(v) else int(v) for v in df["id"].tolist()]
