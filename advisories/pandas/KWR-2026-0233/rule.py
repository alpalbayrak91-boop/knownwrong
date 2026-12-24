import random


def sample(rng: random.Random):
    n = rng.randint(2, 7)
    fill = rng.choice(["nan", 0.0])
    values = [rng.choice([None, 0.0, 1.0, 2.0, 3.0, 4.0]) if fill == "nan"
              else rng.choice([0.0, 0.0, 1.0, 2.0, 3.0, 4.0]) for _ in range(n)]
    index_type = rng.choice(["integer", "block"])
    mode = rng.choice(["direct", "direct", "cmp_other", "cmp_scalar", "dense"])
    if mode == "direct":
        mask_fill = rng.choice([False, True, "nan"])
        k = rng.randint(0, n)
        indices = sorted(rng.sample(range(n), k))
        sp_values = [rng.choice([True, False]) for _ in range(k)]
        return {"values": values, "fill": fill, "index_type": index_type,
                "sp_values": sp_values, "indices": indices, "mask_fill": mask_fill}
    if mode == "cmp_other":
        op = rng.choice([">", "<", ">=", "<=", "==", "!="])
        other = [rng.choice([0.0, 1.0, 2.0, 3.0, 4.0]) for _ in range(n)]
        return {"values": values, "fill": fill, "index_type": index_type,
                "op": op, "other": other}
    if mode == "cmp_scalar":
        op = rng.choice([">", "<", ">=", "<=", "==", "!="])
        scalar = rng.choice([0.0, 1.5, 2.5, 5.0])
        return {"values": values, "fill": fill, "index_type": index_type,
                "op": op, "scalar": scalar}
    return {"values": values, "fill": fill, "index_type": index_type,
            "dense_mask": [rng.choice([True, False]) for _ in range(n)]}


def _cmp(op, a, b):
    if op == ">":
        return a > b
    if op == "<":
        return a < b
    if op == ">=":
        return a >= b
    if op == "<=":
        return a <= b
    if op == "==":
        return a == b
    if op == "!=":
        return a != b
    raise ValueError(op)


def applies(p):
    if "dense_mask" in p or "scalar" in p:
        return False
    if "sp_values" in p:
        mf = p["mask_fill"]
        if mf == "nan":
            return False
        return any(bool(v) == bool(mf) for v in p["sp_values"])
    if "other" in p:
        values = [float("nan") if v is None else float(v) for v in p["values"]]
        fill = float("nan") if p["fill"] == "nan" else float(p["fill"])
        # The comparison mask's fill_value is the op applied to fill vs fill.
        mask_fill = _cmp(p["op"], fill, fill)
        def is_fill(x):
            return x != x if fill != fill else x == fill
        # Binary op stores every position where either side differs from fill.
        stored = [i for i, (v, o) in enumerate(zip(values, p["other"]))
                  if not is_fill(v) or not is_fill(float(o))]
        return any(_cmp(p["op"], values[i], float(p["other"][i])) == mask_fill for i in stored)
    return False


def workaround(p):
    import pandas as pd
    from pandas.core.arrays.sparse import IntIndex

    fill = float("nan") if p["fill"] == "nan" else p["fill"]
    kind = p.get("index_type", "integer")
    arr = pd.arrays.SparseArray(p["values"], fill_value=fill, kind=kind)
    if "other" in p:
        mask = _cmp(p["op"], arr, p["other"]).to_dense()
    elif "scalar" in p:
        mask = _cmp(p["op"], arr, p["scalar"]).to_dense()
    elif "sp_values" in p:
        mf = float("nan") if p["mask_fill"] == "nan" else p["mask_fill"]
        idx = IntIndex(len(p["values"]), p["indices"])
        mask = pd.arrays.SparseArray(p["sp_values"], sparse_index=idx, fill_value=mf, dtype="bool").to_dense()
    else:
        mask = p["dense_mask"]
    selected = arr[mask]
    return [None if v != v else float(v) for v in selected.to_dense().tolist()]
