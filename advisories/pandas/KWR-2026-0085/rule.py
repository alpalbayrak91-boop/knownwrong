import random

NULLABLE = (
    "Int8", "Int16", "Int32", "Int64",
    "UInt8", "UInt16", "UInt32", "UInt64",
    "Float32", "Float64",
    "boolean", "string",
)


def sample(rng: random.Random):
    dtype = rng.choice([*NULLABLE, "int64", "float64", "bool"])
    op = rng.choice(["loc", "iloc"])
    rows = rng.choice(["all", "slice"])
    ncols = rng.choice([1, 1, 2])
    if op == "loc":
        boxes = ["list", "ndarray", "index", "ea", "series"]
    elif ncols == 1:
        boxes = ["list", "ndarray", "index", "ea"]
    else:
        boxes = ["ndarray"]
    mask_box = rng.choice(boxes)
    length = rng.randint(1, 5)

    if dtype in ("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "int64"):
        values = [rng.choice([1, 2, 5, 10]) for _ in range(length)]
        scalars = ["NA", 99, 0, values[0]] if dtype != "int64" else [99, 0, values[0]]
    elif dtype in ("Float64", "Float32", "float64"):
        values = [rng.choice([1.0, 2.5, 4.0]) for _ in range(length)]
        scalars = ["NA", "nan", 9.5, values[0]] if dtype != "float64" else ["nan", 9.5, values[0]]
    elif dtype in ("boolean", "bool"):
        values = [rng.choice([True, False]) for _ in range(length)]
        scalars = ["NA", True, False] if dtype == "boolean" else [True, False]
    else:
        values = [rng.choice(["a", "b", "c"]) for _ in range(length)]
        scalars = ["NA", "z", values[0]]

    if ncols == 1:
        mask = [True] if (dtype in ("int64", "float64", "bool") and rng.random() < 0.35) else [False]
    else:
        mask = rng.choice([[False, False], [True, False], [False, True]])

    return {
        "dtype": dtype,
        "op": op,
        "rows": rows,
        "mask_box": mask_box,
        "values": values,
        "mask": mask,
        "value": rng.choice(scalars),
    }


def _cell(val, dtype):
    if val in ("NA", "nan", None):
        return "nan" if dtype == "float64" else "<NA>"
    if dtype in ("Float64", "Float32", "float64"):
        return str(float(val))
    return str(val)


def applies(p):
    if p["dtype"] not in NULLABLE or p["mask"] != [False]:
        return False
    hit_rows = p["values"] if p["rows"] == "all" else p["values"][:2]
    fill = _cell(p["value"], p["dtype"])
    return any(_cell(v, p["dtype"]) != fill for v in hit_rows)


def workaround(p):
    import numpy as np
    import pandas as pd

    ncols = len(p["mask"])
    df = pd.DataFrame({f"c{i}": p["values"] for i in range(ncols)}, dtype=p["dtype"])
    raw = p["mask"]
    if p["mask_box"] == "ndarray":
        mask = np.array(raw, dtype=bool)
    elif p["mask_box"] == "index":
        mask = pd.Index(raw, dtype=bool)
    elif p["mask_box"] == "ea":
        mask = pd.array(raw, dtype="boolean")
    elif p["mask_box"] == "series":
        mask = pd.Series(raw, index=df.columns)
    else:
        mask = list(raw)

    val = pd.NA if p["value"] == "NA" else (np.nan if p["value"] == "nan" else p["value"])
    if any(mask):
        if p["op"] == "loc":
            rows = slice(None) if p["rows"] == "all" else slice(0, 1)
            df.loc[rows, mask] = val
        else:
            rows = slice(None) if p["rows"] == "all" else slice(0, 2)
            df.iloc[rows, mask] = val

    return [[str(v) for v in df.iloc[:, j].tolist()] for j in range(ncols)]
