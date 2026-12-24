import random


def _col(rng, n_levels, allow_empty=True):
    if n_levels == 1:
        return rng.choice(["A", "B", "C", ""]) if allow_empty else rng.choice(["A", "B", "C"])
    top = rng.choice(["A", "B", "C", "D", ""])
    mid = rng.choice(["a", "b", "c", ""]) if allow_empty else rng.choice(["a", "b", "c"])
    if n_levels == 2:
        return [top, mid]
    last = rng.choice(["x", "y", ""]) if allow_empty else rng.choice(["x", "y"])
    return [top, mid, last]


def _unique_cols(rng, n_levels, k):
    out = []
    seen = set()
    for _ in range(20):
        c = _col(rng, n_levels, allow_empty=True)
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
        # Avoid 1-column MultiIndex with all levels after level 0 equal to '' (returns a Series, AttributeError)
        while True:
            cols = _unique_cols(rng, n_levels, rng.randint(1, 2))
            if not (n_levels >= 2 and len(cols) == 1 and all(x == "" for x in cols[0][1:])):
                break
        return {"fn": fn, "left": cols, "index": idx}

    left = _unique_cols(rng, n_levels, rng.randint(1, 2))
    right = _unique_cols(rng, n_levels, rng.randint(1, 2))
    # Avoid colliding column names across left and right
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
        return is_multi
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
        res = df1.iloc[:]
        return [str(c) for c in res.columns]
    df2 = _make_df(pd, p["right"], p["index"], start=11)
    res = pd.concat([df1, df2], axis=1)
    return [str(c) for c in res.columns]
