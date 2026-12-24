import random


def _val_for(kind, i):
    if kind == "int":
        return i + 1
    if kind == "float":
        return float(i) + 0.5
    if kind == "bool":
        return bool(i % 2 == 0)
    if kind == "str":
        return ["a", "b", "c", "d"][i]
    return [1, "x", 2, "y"][i]


def sample(rng: random.Random):
    ncols = rng.choice([2, 3])
    kinds = [rng.choice(["int", "float", "bool", "str", "mixed"]) for _ in range(ncols)]
    nrows = rng.choice([1, 2, 2, 3, 3])
    mode = rng.choice(["slice", "slice", "explicit_object", "explicit_object", "default"])
    data = [[_val_for(k, i) for k in kinds] for i in range(nrows)]
    if nrows >= 2 and rng.random() < 0.3:
        r_idx = rng.randrange(nrows)
        c_idx = rng.randrange(ncols)
        data[r_idx][c_idx] = None
    if mode == "slice":
        extra = ["z" if k in ("int", "float", "bool") else 99 for k in kinds]
        data.append(extra)
        rows = list(range(nrows))
        explicit_object = False
    else:
        rows = list(range(nrows))
        explicit_object = mode == "explicit_object"

    infer_objects = rng.choice([True, True, True, False])
    convert_string = rng.choice([True, True, False])
    convert_integer = rng.choice([True, True, False])
    convert_boolean = rng.choice([True, True, False])
    convert_floating = rng.choice([True, True, False])
    return {
        "data": data,
        "columns": [f"c{i}" for i in range(ncols)],
        "rows": rows,
        "explicit_object": explicit_object,
        "kwargs": {
            "infer_objects": infer_objects,
            "convert_string": convert_string,
            "convert_integer": convert_integer,
            "convert_boolean": convert_boolean,
            "convert_floating": convert_floating,
        },
    }


def _col_kind(vals):
    non_null = [v for v in vals if v is not None]
    if not non_null:
        return "all_none"
    if all(isinstance(v, str) for v in non_null):
        return "str"
    if all(isinstance(v, bool) for v in non_null):
        return "bool"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "int"
    if all(isinstance(v, float) for v in non_null):
        return "float"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "float"
    return "mixed"


def applies(p):
    rows = p["rows"]
    if len(rows) < 2:
        return False
    kw = p.get("kwargs", {})
    if not kw.get("infer_objects", True):
        return False
    if not any(kw.get(k, True) for k in ("convert_string", "convert_integer", "convert_boolean", "convert_floating")):
        return False
    data = p["data"]
    ncols = len(p["columns"])
    obj_cols = []
    for c in range(ncols):
        col_vals = [data[i][c] for i in range(len(data))]
        all_kind = _col_kind(col_vals)
        is_bool_with_none = all_kind == "bool" and any(v is None for v in col_vals)
        if p.get("explicit_object") or all_kind == "mixed" or is_bool_with_none or all_kind == "all_none":
            obj_cols.append(c)
    if len(obj_cols) < 2:
        return False
    kept_kinds = [_col_kind([data[i][c] for i in rows]) for c in obj_cols]
    has_str = "str" in kept_kinds
    has_other_typed = any(k in ("int", "float", "bool") for k in kept_kinds)
    return has_str and has_other_typed


def workaround(p):
    import pandas as pd

    kw = dict(p.get("kwargs", {}))
    if p.get("explicit_object"):
        df = pd.DataFrame(data=p["data"], columns=p["columns"], dtype=object)
    else:
        df = pd.DataFrame(data=p["data"], columns=p["columns"])
    if p["rows"] != list(range(len(p["data"]))):
        df = df.loc[p["rows"]].copy()
    out = pd.DataFrame({c: df[c].convert_dtypes(**kw) for c in df.columns}, index=df.index)
    return {
        "shape": list(out.shape),
        "lengths": [int(out[c].shape[0]) for c in out.columns],
        "values": [
            [None if pd.isna(v) else (float(v) if isinstance(v, (bool, int, float)) else str(v))
             for v in out[c].tolist()]
            for c in out.columns
        ],
    }
