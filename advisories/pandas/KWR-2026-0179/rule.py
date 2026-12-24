import random


def _col(rng, n_levels, allow_empty=True, int_top=False):
    if n_levels == 1:
        if int_top:
            return rng.choice([0, 1, 2])
        return rng.choice(["A", "B", "C", ""]) if allow_empty else rng.choice(["A", "B", "C"])
    top = rng.choice([0, 1, 2]) if int_top else rng.choice(["A", "B", "C", "D", ""])
    mid = rng.choice(["a", "b", "c", ""]) if allow_empty else rng.choice(["a", "b", "c"])
    if n_levels == 2:
        return [top, mid]
    last = rng.choice(["x", "y", ""]) if allow_empty else rng.choice(["x", "y"])
    return [top, mid, last]


def _unique_cols(rng, n_levels, k, int_top=False):
    out = []
    seen = set()
    for _ in range(20):
        c = _col(rng, n_levels, allow_empty=True, int_top=int_top)
        key = tuple(c) if isinstance(c, list) else c
        if key not in seen:
            seen.add(key)
            out.append(c)
        if len(out) >= k:
            break
    return out


def sample(rng: random.Random):
    fn = rng.choice(["df.join", "merge", "df[:]"])
    n_levels = rng.choice([1, 2, 2, 2, 3])
    idx = ["x", "y", "z"][:rng.randint(2, 3)]
    if fn == "df[:]":
        int_top = rng.random() < 0.25
        cols = _unique_cols(rng, n_levels, rng.randint(1, 2), int_top=int_top)
        sl = rng.choice([None, [None, None], [0, 1], [1, None], ["x", "y"]])
        out = {"fn": fn, "left": cols, "index": idx}
        if sl is not None:
            out["slice"] = sl
        return out

    left = _unique_cols(rng, n_levels, rng.randint(1, 2))
    right = _unique_cols(rng, n_levels, rng.randint(1, 2))
    l_set = {tuple(c) if isinstance(c, list) else c for c in left}
    right = [c for c in right if (tuple(c) if isinstance(c, list) else c) not in l_set]
    if not right:
        alt = _col(rng, n_levels, allow_empty=False)
        if isinstance(alt, list):
            alt[0] = "Z"
        else:
            alt = "Z"
        right = [alt]
    how = rng.choice(["left", "right", "inner", "outer"])
    return {"fn": fn, "how": how, "left": left, "right": right, "index": idx}


def applies(p):
    left = p["left"]
    is_multi = isinstance(left[0], list)
    if p["fn"] == "df[:]":
        if not is_multi:
            return False
        sl = p.get("slice")
        if sl is None or (sl[0] is None and sl[1] is None):
            return True
        bound = sl[0] if sl[0] is not None else sl[1]
        is_int_slice = isinstance(bound, int)
        is_int_top = isinstance(left[0][0], int)
        return not (is_int_slice and not is_int_top)
    if not is_multi:
        return False
    right = p["right"]
    l_bad = len(left) == 1 and all(x == "" for x in left[0][1:])
    r_bad = len(right) == 1 and all(x == "" for x in right[0][1:])
    return l_bad or r_bad


def _make_df(pd, cols, index, start=1):
    if isinstance(cols[0], list):
        c_tuples = [tuple(c) for c in cols]
        return pd.DataFrame({c: list(range(start, start + len(index))) for c in c_tuples}, index=index)
    return pd.DataFrame({c: list(range(start, start + len(index))) for c in cols}, index=index)


def workaround(p):
    import pandas as pd

    df1 = _make_df(pd, p["left"], p["index"], start=1)
    if p["fn"] == "df[:]":
        sl = p.get("slice")
        if sl is None or (sl[0] is None and sl[1] is None):
            res = df1.iloc[:]
        elif isinstance(sl[0] if sl[0] is not None else sl[1], int):
            res = df1.iloc[slice(*sl)]
        else:
            res = df1.loc[slice(*sl)]
        return [str(c) for c in res.columns]
    df2 = _make_df(pd, p["right"], p["index"], start=11)
    res = pd.concat([df1, df2], axis=1)
    return [str(c) for c in res.columns]
