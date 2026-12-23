"""Stored False values in a SparseArray comparison mask corrupt boolean indexing."""


def cases():
    values = [1.0, 0.0, -1.0, None]
    return [
        ("gt self+1, every stored result is False", True,
         {"values": values, "fill": None, "other": "self_plus_1"}),
        ("gt sparse with additional stored positions", True,
         {"values": values, "fill": None, "other": [0.0, 1.0, 2.0, 3.0]}),
        ("gt all-zero sparse, stored False values remain", True,
         {"values": values, "fill": None, "other": [0.0, 0.0, 0.0, 0.0]}),
        ("gt scalar, mixed result is re-sparsified", False,
         {"values": values, "fill": None, "other": 0.5}),
        ("gt scalar, every stored result is True", False,
         {"values": values, "fill": None, "other": -2.0}),
        ("gt sparse, False occurs only outside the index union", False,
         {"values": values, "fill": None, "other": [-5.0, -5.0, -5.0, 0.0]}),
    ]


def _dense(values):
    return [float("nan") if value is None else float(value) for value in values]


def observed(p):
    import pandas as pd

    sa = pd.arrays.SparseArray(p["values"], fill_value=p["fill"])
    other = p["other"]
    if other == "self_plus_1":
        rhs = sa + 1
    elif isinstance(other, list):
        rhs = pd.arrays.SparseArray(other, fill_value=0.0)
    else:
        rhs = other

    mask = sa > rhs
    # The mask's dense values are correct even on the affected release; this
    # public selection exposes the consequences of its stale stored positions.
    return sa[mask].to_dense().tolist()


def expected(p):
    # Elementwise > makes every comparison involving nan False. Boolean indexing
    # keeps exactly the left-hand values for which that computed mask is True.
    a = _dense(p["values"])
    other = p["other"]
    if other == "self_plus_1":
        b = [x + 1.0 for x in a]
    elif isinstance(other, list):
        b = _dense(other)
    else:
        b = [float(other)] * len(a)
    return [x for x, y in zip(a, b) if x > y]
