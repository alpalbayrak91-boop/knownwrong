import random


def sample(rng: random.Random):
    shape_pair = rng.choice([
        ([5], [5]), ([6], [6]), ([8], [8]),
        ([3, 2], [3, 2]), ([3, 2], [2, 3]), ([2, 2, 2], [2, 2, 2]),
    ])
    shape, shape_y = shape_pair
    n = 1
    for dim in shape:
        n *= dim
    dtype = rng.choice(["float64", "float32", "int64", "int32", "int16", "uint8"])
    if dtype == "uint8":
        x = [rng.randint(0, 60) for _ in range(n)]
        y = [rng.randint(0, 60) for _ in range(n)]
    elif "int" in dtype:
        x = [rng.randint(-20, 20) for _ in range(n)]
        y = [rng.randint(-20, 20) for _ in range(n)]
    else:
        x = [round(rng.uniform(-10.0, 10.0), 2) for _ in range(n)]
        y = [round(rng.uniform(-10.0, 10.0), 2) for _ in range(n)]

    mode = rng.choice([
        "same_none", "same_mask", "diff_both", "diff_x_only", "diff_y_only",
        "mean_preserving_extra", "const_on_common",
    ])
    if mode == "mean_preserving_extra":
        # Common pairs have exact mean; extra unmasked entry equals that mean.
        shift = rng.randint(5, 20) if dtype == "uint8" else rng.randint(-8, 8)
        x = [shift - 2, shift, shift + 2] + [shift] * (n - 3)
        if "float" in dtype:
            x = [float(v) for v in x]
        mx = None if rng.random() < 0.5 else [0] * n
        my = [0, 0, 0] + [1] * (n - 3)
    elif mode == "const_on_common":
        # Constant on shared pairs, nonconstant on own unmasked values.
        cval = 10 if dtype == "uint8" else -3
        alt = cval + 5
        x = [cval] * (n - 1) + [alt]
        if "float" in dtype:
            x = [float(v) for v in x]
        mx = [0] * n
        my = [0] * (n - 1) + [1]
    elif mode == "same_none":
        mx = None if rng.random() < 0.5 else [0] * n
        my = None if rng.random() < 0.5 else [0] * n
    elif mode == "same_mask":
        k = rng.randint(1, n - 3)
        idx = set(rng.sample(range(n), k))
        mx = [1 if i in idx else 0 for i in range(n)]
        my = list(mx)
    elif mode == "diff_both":
        k1 = rng.randint(1, min(2, n - 3))
        idx1 = set(rng.sample(range(n), k1))
        rem = [i for i in range(n) if i not in idx1]
        k2 = rng.randint(1, min(2, len(rem) - 3)) if len(rem) > 3 else 0
        idx2 = set(rng.sample(rem, k2)) if k2 else set()
        mx = [1 if i in idx1 else 0 for i in range(n)]
        my = [1 if i in idx2 else 0 for i in range(n)]
    elif mode == "diff_x_only":
        k = rng.randint(1, n - 3)
        idx = set(rng.sample(range(n), k))
        mx = [1 if i in idx else 0 for i in range(n)]
        my = None if rng.random() < 0.5 else [0] * n
    else:
        k = rng.randint(1, n - 3)
        idx = set(rng.sample(range(n), k))
        mx = None if rng.random() < 0.5 else [0] * n
        my = [1 if i in idx else 0 for i in range(n)]

    mx_b = mx if mx is not None else [0] * n
    my_b = my if my is not None else [0] * n
    own_x = [i for i in range(n) if not mx_b[i]]
    own_y = [i for i in range(n) if not my_b[i]]
    if len({x[i] for i in own_x}) < 2:
        x[own_x[0]] = x[own_x[0]] + 1
    if len({y[i] for i in own_y}) < 2:
        y[own_y[0]] = y[own_y[0]] + 1
    if mode != "const_on_common":
        common = [i for i in range(n) if not mx_b[i] and not my_b[i]]
        if len({x[i] for i in common}) < 2:
            x[common[0]] = x[common[0]] + 1
        if len({y[i] for i in common}) < 2:
            y[common[0]] = y[common[0]] + 1
    res = {"x": x, "y": y, "mx": mx, "my": my, "dtype": dtype, "shape": shape}
    if shape_y != shape:
        res["shape_y"] = shape_y
    return res


def applies(p):
    n = len(p["x"])
    mx = [bool(v) for v in p["mx"]] if p["mx"] is not None else [False] * n
    my = [bool(v) for v in p["my"]] if p["my"] is not None else [False] * n
    if mx == my:
        return False
    common = [i for i in range(n) if not mx[i] and not my[i]]
    if len(common) < 3:
        return False
    own_x = {p["x"][i] for i in range(n) if not mx[i]}
    own_y = {p["y"][i] for i in range(n) if not my[i]}
    return len(own_x) > 1 and len(own_y) > 1


def workaround(p):
    import numpy as np
    from scipy.stats import pearsonr

    shape_x = tuple(p.get("shape", [len(p["x"])]))
    shape_y = tuple(p.get("shape_y", shape_x))
    dtype = p.get("dtype", "float64")
    x_arr = np.asarray(p["x"], dtype=dtype).reshape(shape_x)
    y_arr = np.asarray(p["y"], dtype=dtype).reshape(shape_y)
    x = np.ma.masked_array(x_arr, mask=np.asarray(p["mx"], dtype=bool).reshape(shape_x)) if p["mx"] is not None else x_arr
    y = np.ma.masked_array(y_arr, mask=np.asarray(p["my"], dtype=bool).reshape(shape_y)) if p["my"] is not None else y_arr
    xr = np.ma.asarray(x).ravel()
    yr = np.ma.asarray(y).ravel()
    m = np.ma.getmaskarray(xr) | np.ma.getmaskarray(yr)
    r, pv = pearsonr(np.ma.array(xr, mask=m).compressed(), np.ma.array(yr, mask=m).compressed())
    return [float(r), float(pv)]
