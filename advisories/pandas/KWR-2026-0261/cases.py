"""Stored fill_value entries in a SparseArray comparison mask corrupt boolean indexing."""


def cases():
    values = [1.0, 0.0, -1.0, None]
    return [
        ("gt self+1, every stored result is False", True,
         {"values": values, "fill": None, "op": ">", "other": "self_plus_1"}),
        ("gt sparse with additional stored positions", True,
         {"values": values, "fill": None, "op": ">", "other": [0.0, 1.0, 2.0, 3.0]}),
        ("ne sparse with nan fill, stored True remains", True,
         {"values": values, "fill": None, "op": "!=", "other": [0.0, 0.0, 0.0, 0.0]}),
        ("gt all-zero sparse, stored False values remain", True,
         {"values": values, "fill": None, "op": ">", "other": [0.0, 0.0, 0.0, 0.0]}),
        ("gt scalar, mixed result is re-sparsified", False,
         {"values": values, "fill": None, "op": ">", "other": 0.5}),
        ("gt scalar, every stored result is True", False,
         {"values": values, "fill": None, "op": ">", "other": -2.0}),
        ("gt sparse, False occurs only outside the index union", False,
         {"values": values, "fill": None, "op": ">", "other": [-5.0, -5.0, -5.0, 0.0]}),
    ]


def _dense(values):
    return [float("nan") if value is None else float(value) for value in values]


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


def observed(p):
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

    mask = _cmp(p.get("op", ">"), sa, rhs)
    return [None if v != v else float(v) for v in sa[mask].to_dense().tolist()]


def expected(p):
    a = _dense(p["values"])
    other = p["other"]
    if other == "self_plus_1":
        b = [x + 1.0 for x in a]
    elif isinstance(other, list):
        b = _dense(other)
    else:
        b = [float(other)] * len(a)
    op = p.get("op", ">")
    return [None if x != x else x for x, y in zip(a, b) if _cmp(op, x, y)]
