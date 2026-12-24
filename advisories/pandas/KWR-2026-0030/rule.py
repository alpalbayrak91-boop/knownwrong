import random


def sample(rng: random.Random):
    op = rng.choice(["df_concat", "ser_concat", "df_concat_cols", "index_append"])
    cat_type = rng.choice(["str", "int"])
    if cat_type == "str":
        base = ["a", "b", "c", "d"][:rng.choice([2, 3, 4])]
    else:
        base = [1, 2, 3, 4][:rng.choice([2, 3, 4])]
    n_items = rng.choice([2, 3])
    p = {"op": op, "ignore_index": (rng.random() < 0.08 if op != "index_append" else False)}

    first_cats = list(base)
    rng.shuffle(first_cats)
    p["idx1"] = [rng.choice(first_cats + ([None] if rng.random() < 0.1 else [])) for _ in range(rng.randint(0, 3))]
    p["cats1"] = None if rng.random() < 0.08 else first_cats
    p["ordered1"] = rng.random() < 0.12

    for i in range(2, n_items + 1):
        mode = rng.random()
        if p["cats1"] is None:
            cats = None
        elif mode < 0.20:
            cats = list(first_cats)
        elif mode < 0.30:
            # subset (not equal set)
            cats = first_cats[:-1] if len(first_cats) > 1 else list(first_cats)
        elif mode < 0.40:
            cats = None
        else:
            cats = list(first_cats)
            rng.shuffle(cats)
        pool = cats if cats is not None else first_cats
        vals = [rng.choice(pool) for _ in range(rng.randint(1, 3))]
        if rng.random() < 0.15:
            vals[rng.randrange(len(vals))] = None
        p[f"idx{i}"] = vals
        p[f"cats{i}"] = cats
        p[f"ordered{i}"] = rng.random() < 0.12
    return p


def applies(p):
    if p.get("ignore_index", False):
        return False
    if p.get("cats1") is None or p.get("ordered1", False):
        return False
    if "idx2" not in p:
        return False
    cats1 = p["cats1"]
    pos1 = {c: idx for idx, c in enumerate(cats1)}
    set1 = set(cats1)
    # _is_dtype_compat succeeds for all items only if all categorical indexes
    # are unordered with the exact same category set.
    items = []
    for i in (2, 3):
        if f"idx{i}" not in p:
            continue
        vals_i = p[f"idx{i}"]
        cats_i = p[f"cats{i}"]
        if cats_i is None:
            if any(v is not None and v not in set1 for v in vals_i):
                return False
            continue
        if p.get(f"ordered{i}", False) or set(cats_i) != set1:
            return False
        items.append((vals_i, cats_i))
    for vals, cats_i in items:
        pos_i = {c: idx for idx, c in enumerate(cats_i)}
        for v in vals:
            if v is not None and pos_i[v] != pos1[v]:
                return True
    return False


def workaround(p):
    import pandas as pd

    op = p.get("op", "df_concat")
    cats1 = p.get("cats1")
    items = []
    for i in (1, 2, 3):
        if f"idx{i}" not in p:
            continue
        vals = p[f"idx{i}"]
        cats = p[f"cats{i}"]
        ordered = p.get(f"ordered{i}", False)
        if cats is None:
            index = pd.Index(vals)
        else:
            index = pd.CategoricalIndex(vals, categories=cats, ordered=ordered)
            if i > 1 and cats1 is not None and not ordered and set(cats) == set(cats1):
                index = index.set_categories(cats1)
        items.append((i, index))

    if op == "index_append":
        out_idx = items[0][1].append([idx for _, idx in items[1:]]) if len(items) > 1 else items[0][1]
        return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out_idx.tolist()]
    if op == "ser_concat":
        sers = [pd.Series(list(range(len(idx))), index=idx, dtype=float) for _, idx in items]
        out = pd.concat(sers, ignore_index=p.get("ignore_index", False))
        return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out.index.tolist()]
    if op == "df_concat_cols":
        frames = [pd.DataFrame([list(range(len(idx)))], columns=idx) for _, idx in items]
        out = pd.concat(frames, axis=1, ignore_index=p.get("ignore_index", False))
        return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out.columns.tolist()]
    frames = [pd.DataFrame({"A": [i] * len(idx)}, index=idx) for i, idx in items]
    out = pd.concat(frames, ignore_index=p.get("ignore_index", False))
    return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out.index.tolist()]
