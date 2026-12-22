"""SparseArray boolean indexing uses the mask's sparse index instead of its Boolean values."""


def cases():
    return [
        ("comparison mask, nan fill", True,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "other": [3.0, 3.0, 4.0, 1.0, 0.0, 0.0]}),
        ("comparison mask, zero fill", True,
         {"values": [1.0, 2.0, 3.0, 4.0, 0.0, 0.0], "fill": 0.0,
          "other": [3.0, 3.0, 4.0, 1.0, 0.0, 0.0]}),
        ("comparison mask, integer dtype", True,
         {"values": [1, 2, 3, 4, 0, 0], "fill": 0,
          "other": [3, 3, 4, 1, 0, 0]}),
        ("logical and of two comparison masks", True,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "other": [3.0, 3.0, 4.0, 1.0, 0.0, 0.0],
          "second": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}),
        ("scalar comparison mask is re-sparsified", False,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "scalar": 2.5}),
        ("dense Boolean list mask", False,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "dense_mask": [False, False, True, True, False, False]}),
        ("direct sparse mask stores only True values", False,
         {"values": [1.0, 2.0, 3.0, 4.0, None, None], "fill": "nan",
          "sparse_mask": [False, True, False, True, False, False]}),
    ]


def observed(p):
    import pandas as pd

    fill = float("nan") if p["fill"] == "nan" else p["fill"]
    arr = pd.arrays.SparseArray(p["values"], fill_value=fill)

    if "other" in p:
        mask = arr > p["other"]
        if "second" in p:
            mask = mask & (arr > p["second"])
        selected = arr[mask]
    elif "scalar" in p:
        selected = arr[arr > p["scalar"]]
    elif "sparse_mask" in p:
        mask = pd.arrays.SparseArray(p["sparse_mask"], fill_value=False)
        selected = arr[mask]
    else:
        selected = arr[p["dense_mask"]]

    return [None if v != v else float(v) for v in selected.to_dense().tolist()]


def expected(p):
    # Boolean indexing selects exactly the positions where the mask is True.
    # Comparisons involving NaN are False, so missing values are not selected
    # by any of the comparison masks here.
    values = [float("nan") if v is None else float(v) for v in p["values"]]

    if "other" in p:
        mask = [v > o for v, o in zip(values, p["other"])]
        if "second" in p:
            mask = [m and (v > s)
                    for m, v, s in zip(mask, values, p["second"])]
    elif "scalar" in p:
        mask = [v > p["scalar"] for v in values]
    elif "sparse_mask" in p:
        mask = list(p["sparse_mask"])
    else:
        mask = list(p["dense_mask"])

    return [None if v != v else v
            for v, keep in zip(values, mask) if keep]
