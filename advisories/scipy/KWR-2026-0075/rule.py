import random


def sample(rng: random.Random):
    shape = rng.choice([[5], [6], [8], [3, 2], [4, 2]])
    n = 1
    for dim in shape:
        n *= dim
    dtype = rng.choice(["float64", "float32", "int64"])
    if dtype == "int64":
        x = [rng.randint(-20, 20) for _ in range(n)]
        y = [rng.randint(-20, 20) for _ in range(n)]
    else:
        x = [round(rng.uniform(-10.0, 10.0), 3) for _ in range(n)]
        y = [round(rng.uniform(-10.0, 10.0), 3) for _ in range(n)]

    mode = rng.choice(["same_none", "same_mask", "diff_both", "diff_x_only", "diff_y_only"])
    if mode == "same_none":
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

    # Ensure common unmasked values are nonconstant in both x and y.
    mx_b = mx if mx is not None else [0] * n
    my_b = my if my is not None else [0] * n
    common = [i for i in range(n) if not mx_b[i] and not my_b[i]]
    if len({x[i] for i in common}) < 2:
        x[common[0]] += 1
    if len({y[i] for i in common}) < 2:
        y[common[0]] += 1
    return {"x": x, "y": y, "mx": mx, "my": my, "dtype": dtype, "shape": shape}


def applies(p):
    n = len(p["x"])
    mx = [bool(v) for v in p["mx"]] if p["mx"] is not None else [False] * n
    my = [bool(v) for v in p["my"]] if p["my"] is not None else [False] * n
    if mx == my:
        return False
    common = [i for i in range(n) if not mx[i] and not my[i]]
    if len(common) < 3:
        return False
    return len({p["x"][i] for i in common}) > 1 and len({p["y"][i] for i in common}) > 1


def workaround(p):
    import numpy as np
    from scipy.stats import pearsonr

    shape = tuple(p.get("shape", [len(p["x"])]))
    dtype = p.get("dtype", "float64")
    x_arr = np.asarray(p["x"], dtype=dtype).reshape(shape)
    y_arr = np.asarray(p["y"], dtype=dtype).reshape(shape)
    x = np.ma.masked_array(x_arr, mask=np.asarray(p["mx"], dtype=bool).reshape(shape)) if p["mx"] is not None else x_arr
    y = np.ma.masked_array(y_arr, mask=np.asarray(p["my"], dtype=bool).reshape(shape)) if p["my"] is not None else y_arr
    m = np.ma.getmaskarray(x) | np.ma.getmaskarray(y)
    r, pv = pearsonr(np.ma.array(x, mask=m).compressed(), np.ma.array(y, mask=m).compressed())
    return [float(r), float(pv)]
