import random


def sample(rng: random.Random):
    n = rng.randint(2, 6)
    fill = rng.choice([None, 0.0])
    values = [rng.choice([None, -1.0, 0.0, 1.0, 2.0]) if fill is None
              else rng.choice([-1.0, 0.0, 0.0, 1.0, 2.0]) for _ in range(n)]
    op = rng.choice([">", "<", ">=", "<=", "==", "!="])
    index_type = rng.choice(["integer", "block"])
    mode = rng.choice(["list", "list", "self_plus_1", "scalar"])
    if mode == "self_plus_1":
        return {"values": values, "fill": fill, "op": op, "other": "self_plus_1", "index_type": index_type}
    if mode == "scalar":
        return {"values": values, "fill": fill, "op": op, "other": rng.choice([-2.0, 0.0, 0.5, 5.0]), "index_type": index_type}
    other_fill = rng.choice([0.0, None])
    other = [rng.choice([0.0, 0.0, 1.0, -2.0]) if other_fill == 0.0
             else rng.choice([None, 0.0, 1.0, -2.0]) for _ in range(n)]
    return {"values": values, "fill": fill, "op": op, "other": other,
            "other_fill": other_fill, "index_type": index_type}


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


def _is_fill(x, f):
    return x != x if f != f else x == f


def applies(p):
    other = p["other"]
    if not isinstance(other, list) and other != "self_plus_1":
        return False
    op = p.get("op", ">")
    a = [float("nan") if v is None else float(v) for v in p["values"]]
    fa = float("nan") if p["fill"] is None else float(p["fill"])
    if other == "self_plus_1":
        b = [x + 1.0 for x in a]
        fb = fa + 1.0
    else:
        b = [float("nan") if v is None else float(v) for v in other]
        fb = float("nan") if p.get("other_fill", 0.0) is None else float(p.get("other_fill", 0.0))
    mask_fill = _cmp(op, fa, fb)
    stored = [i for i in range(len(a)) if not _is_fill(a[i], fa) or not _is_fill(b[i], fb)]
    return any(_cmp(op, a[i], b[i]) == mask_fill for i in stored)


def workaround(p):
    import pandas as pd

    kind = p.get("index_type", "integer")
    sa = pd.arrays.SparseArray(p["values"], fill_value=p["fill"], kind=kind, dtype="float64")
    other = p["other"]
    if other == "self_plus_1":
        rhs = sa + 1
    elif isinstance(other, list):
        rhs = pd.arrays.SparseArray(other, fill_value=p.get("other_fill", 0.0), kind=kind, dtype="float64")
    else:
        rhs = other
    mask = _cmp(p.get("op", ">"), sa, rhs).to_dense()
    return [None if v != v else float(v) for v in sa[mask].to_dense().tolist()]
