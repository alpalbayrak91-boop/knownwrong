"""SparseArray.__getitem__ uses the mask's sparse index instead of its stored Boolean values."""


def cases():
    return [
        ("comparison mask, nan fill, gt list", True,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "op": ">", "other": [3.0, 3.0, 4.0, 1.0, 0.0, 0.0]}),
        ("comparison mask, nan fill, ne list (fill_value=True)", True,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "op": "!=", "other": [1.0, 3.0, 4.0, 1.0, 0.0, 0.0]}),
        ("direct sparse mask, fill_value=False storing False", True,
         {"values": [10.0, 20.0, 30.0, 40.0], "fill": 0.0,
          "sp_values": [True, False], "indices": [0, 2], "mask_fill": False}),
        ("direct sparse mask, fill_value=True storing True", True,
         {"values": [10.0, 20.0, 30.0, 40.0], "fill": 0.0,
          "sp_values": [True, False], "indices": [0, 2], "mask_fill": True}),
        ("scalar comparison mask is re-sparsified", False,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "op": ">", "scalar": 2.5}),
        ("direct sparse mask, fill_value=False storing only True", False,
         {"values": [10.0, 20.0, 30.0, 40.0], "fill": 0.0,
          "sp_values": [True, True], "indices": [0, 2], "mask_fill": False}),
        ("direct sparse mask, fill_value=nan storing False", False,
         {"values": [10.0, 20.0, 30.0, 40.0], "fill": 0.0,
          "sp_values": [True, False], "indices": [0, 2], "mask_fill": "nan"}),
        ("dense Boolean list mask", False,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "dense_mask": [False, False, True, True, False, False]}),
    ]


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
    from pandas.core.arrays.sparse import IntIndex

    fill = float("nan") if p["fill"] == "nan" else p["fill"]
    kind = p.get("index_type", "integer")
    arr = pd.arrays.SparseArray(p["values"], fill_value=fill, kind=kind)

    if "other" in p:
        mask = _cmp(p["op"], arr, p["other"])
        selected = arr[mask]
    elif "scalar" in p:
        mask = _cmp(p["op"], arr, p["scalar"])
        selected = arr[mask]
    elif "sp_values" in p:
        mf = float("nan") if p["mask_fill"] == "nan" else p["mask_fill"]
        idx = IntIndex(len(p["values"]), p["indices"])
        mask = pd.arrays.SparseArray(p["sp_values"], sparse_index=idx, fill_value=mf, dtype="bool")
        selected = arr[mask]
    else:
        selected = arr[p["dense_mask"]]

    return [None if v != v else float(v) for v in selected.to_dense().tolist()]


def expected(p):
    values = [float("nan") if v is None else float(v) for v in p["values"]]
    if "other" in p:
        mask = [_cmp(p["op"], v, float(o)) for v, o in zip(values, p["other"])]
    elif "scalar" in p:
        mask = [_cmp(p["op"], v, float(p["scalar"])) for v in values]
    elif "sp_values" in p:
        mf = False if p["mask_fill"] == "nan" else bool(p["mask_fill"])
        mask = [mf] * len(values)
        for pos, val in zip(p["indices"], p["sp_values"]):
            mask[pos] = bool(val)
    else:
        mask = list(p["dense_mask"])
    return [None if v != v else v for v, keep in zip(values, mask) if keep]
