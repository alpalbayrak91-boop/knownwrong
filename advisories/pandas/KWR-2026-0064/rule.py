import math
import random


BUG_DTYPES = {"uint8", "uint16", "uint32", "uint64", "float16", "complex64", "complex128"}


def sample(rng: random.Random):
    nrows = rng.randint(1, 3)
    ncols = rng.randint(1, 3)
    index = [f"r{i}" for i in range(nrows)]
    columns = [f"c{j}" for j in range(ncols)]
    data = [[rng.randint(0, 9) for _ in range(ncols)] for _ in range(nrows)]
    dtype = rng.choice([
        "uint8", "uint16", "uint32", "uint64",
        "float16", "complex64", "complex128",
        "int64", "int32", "float64", "float32",
    ])
    op = rng.choice(["reindex", "reindex", "reindex", "reindex_like"])

    def vary_axis(orig, prefix, allow_none):
        mode = rng.choice(["expand", "expand", "reorder", "same", "drop"] + (["none"] if allow_none else []))
        if mode == "none":
            return None
        if mode == "same":
            return list(orig)
        if mode == "reorder" and len(orig) >= 2:
            out = list(orig)
            out[0], out[1] = out[1], out[0]
            return out
        if mode == "drop" and len(orig) >= 2:
            return list(orig[:-1])
        return list(orig) + [f"{prefix}_new"]

    if op == "reindex_like":
        new_index = vary_axis(index, "r", False)
        new_columns = vary_axis(columns, "c", False)
        fill = None
    else:
        new_index = vary_axis(index, "r", True)
        new_columns = vary_axis(columns, "c", True)
        fill = rng.choice([None, 0, 1, 15, 25, 300, -1, 2.5])

    return {
        "op": op,
        "data": data,
        "index": index,
        "columns": columns,
        "new_index": new_index,
        "new_columns": new_columns,
        "fill": fill,
        "dtype": dtype,
    }


def applies(p):
    dtype = p["dtype"]
    if dtype not in BUG_DTYPES:
        return False
    ni = p["new_index"]
    nc = p["new_columns"]
    if ni is None or nc is None:
        return False
    if ni == p["index"] or nc == p["columns"]:
        return False
    has_new = any(r not in p["index"] for r in ni) or any(c not in p["columns"] for c in nc)
    if not has_new:
        return False
    fill = p["fill"]
    if dtype.startswith("uint"):
        if fill is None or isinstance(fill, float) or fill < 0:
            return False
    return True


def workaround(p):
    import pandas as pd

    df = pd.DataFrame(p["data"], index=p["index"], columns=p["columns"], dtype=p["dtype"])
    kwargs = {} if p["fill"] is None else {"fill_value": p["fill"]}
    out = df
    if p["new_index"] is not None:
        out = out.reindex(index=p["new_index"], **kwargs)
    if p["new_columns"] is not None:
        out = out.reindex(columns=p["new_columns"], **kwargs)
    is_c = p["dtype"].startswith("complex")
    res = []
    for row in out.values.tolist():
        r = []
        for v in row:
            if is_c:
                cv = complex(v)
                r.append([None if math.isnan(cv.real) else float(cv.real),
                          None if math.isnan(cv.imag) else float(cv.imag)])
            else:
                fv = float(v)
                r.append(None if math.isnan(fv) else fv)
        res.append(r)
    return res
