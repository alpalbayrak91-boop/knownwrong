"""numpy.quantile and numpy.percentile misapply weights when axis is a tuple or list
of two or more axes in numpy 2.0.0 through 2.3.5, in 2-D and higher (PR #30070)."""


def cases():
    heavy_bottom = [[1.0, 1.0], [1e10, 1e10]]
    uniform_2d = [[1.0, 1.0], [1.0, 1.0]]
    values = [[0.0, 0.0], [1.0, 1.0]]
    v3 = [values, [[10.0, 10.0], [20.0, 20.0]]]
    w3 = [heavy_bottom, heavy_bottom]
    v3_nan_fn = [[[0.0, 0.0], [1.0, 1.0]], [[100.0, 100.0], [200.0, 200.0]]]
    w3_nan_fn = [heavy_bottom, uniform_2d]
    return [
        ("quantile axis=(0,1), median dominated by bottom row", True,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": (0, 1)}),
        ("percentile axis=(0,1), median dominated by bottom row", True,
         {"fn": "percentile", "a": values, "w": heavy_bottom, "q": 50.0, "axis": (0, 1)}),
        ("nanquantile 3-D partial reduction axis=(0,2) with non-leading kept axis", True,
         {"fn": "nanquantile", "a": v3_nan_fn, "w": w3_nan_fn, "q": 0.25, "axis": (0, 2)}),
        ("nanpercentile 3-D partial reduction axis=(0,2) with non-leading kept axis", True,
         {"fn": "nanpercentile", "a": v3_nan_fn, "w": w3_nan_fn, "q": 25.0, "axis": (0, 2)}),
        ("quantile axis=[0,1] as list, median dominated by bottom row", True,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": [0, 1]}),
        ("quantile 3-D partial reduction axis=(1,2)", True,
         {"fn": "quantile", "a": v3, "w": w3, "q": 0.5, "axis": (1, 2)}),
        ("nanquantile 2-D full reduction axis=(0,1) flattens weights consistently", False,
         {"fn": "nanquantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": (0, 1)}),
        ("quantile axis=None reduces values and weights consistently", False,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": None}),
        ("quantile single integer axis=0 does not merge axes", False,
         {"fn": "quantile", "a": values, "w": heavy_bottom, "q": 0.5, "axis": 0}),
        ("quantile multiple axes with equal weights", False,
         {"fn": "quantile", "a": values, "w": uniform_2d, "q": 0.5, "axis": (0, 1)}),
    ]


def _shape(x):
    s = []
    cur = x
    while isinstance(cur, list):
        s.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(s)


def _get_at(x, idx):
    cur = x
    for i in idx:
        cur = cur[i]
    return cur


def _all_indices(shape):
    if not shape:
        return [()]
    rest = _all_indices(shape[1:])
    return [(i,) + r for i in range(shape[0]) for r in rest]


def _weighted_icdf(pairs, q):
    pos = [(float(v), float(w)) for v, w in pairs if w > 0.0]
    pos.sort(key=lambda pair: pair[0])
    total = sum(w for _, w in pos)
    if q <= 0.0:
        return pos[0][0]
    cum = 0.0
    for v, w in pos:
        cum += w
        if cum / total >= q - 1e-15:
            return v
    return pos[-1][0]


def observed(p):
    import numpy as np

    fn = getattr(np, p["fn"])
    res = fn(
        np.asarray(p["a"], dtype=float),
        p["q"],
        axis=p["axis"],
        weights=np.asarray(p["w"], dtype=float),
        method="inverted_cdf",
    )
    if p["axis"] in (0, 1) and _shape(p["a"]) and len(_shape(p["a"])) == 2:
        return float(np.asarray(res).ravel()[0])
    out = np.asarray(res, dtype=float).tolist()
    return float(out) if isinstance(out, (int, float)) else out


def expected(p):
    q = p["q"] / 100.0 if p["fn"] in ("percentile", "nanpercentile") else p["q"]
    sh = _shape(p["a"])
    ndim = len(sh)
    axis = p["axis"]
    if axis in (0, 1) and ndim == 2:
        if axis == 0:
            pairs = [(row_a[0], row_w[0]) for row_a, row_w in zip(p["a"], p["w"])]
        else:
            pairs = list(zip(p["a"][0], p["w"][0]))
        return _weighted_icdf(pairs, q)

    if axis is None:
        red = tuple(range(ndim))
    elif isinstance(axis, int):
        red = (axis % ndim,)
    else:
        red = tuple(ax % ndim for ax in axis)
    kept = tuple(ax for ax in range(ndim) if ax not in red)
    red_shape = tuple(sh[ax] for ax in red)
    kept_shape = tuple(sh[ax] for ax in kept)

    def eval_kept(k_prefix, rem_kept):
        if rem_kept:
            return [eval_kept(k_prefix + (i,), rem_kept[1:]) for i in range(rem_kept[0])]
        pairs = []
        for r_idx in _all_indices(red_shape):
            full = [0] * ndim
            for ax, val in zip(kept, k_prefix):
                full[ax] = val
            for ax, val in zip(red, r_idx):
                full[ax] = val
            ft = tuple(full)
            pairs.append((_get_at(p["a"], ft), _get_at(p["w"], ft)))
        return _weighted_icdf(pairs, q)

    return eval_kept((), kept_shape)
