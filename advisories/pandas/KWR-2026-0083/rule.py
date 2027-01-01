import random


def sample(rng: random.Random):
    fn = rng.choice(["df.join", "merge", "df.merge", "idx.join", "df.align", "s.align"])
    how = rng.choice(["left", "right", "inner", "outer"])
    sort = rng.choice([False, True])
    ordered = rng.choice([False, False, False, True])
    use_cats = rng.random() < 0.9
    if rng.random() < 0.8:
        base = rng.choice([["a", "b"], ["a", "b", "c"], ["x", "y", "z"], [1, 2], [1, 2, 3]])
    else:
        base = ["a", "b", "c", "d"][:rng.randint(2, 4)]

    left_cats = list(base)
    if rng.random() < 0.5:
        rng.shuffle(left_cats)
    right_cats = list(base)
    if rng.random() < 0.7:
        rng.shuffle(right_cats)
        if right_cats == left_cats:
            right_cats = list(reversed(right_cats))

    if rng.random() < 0.15:
        extra = "z_extra" if isinstance(base[0], str) else 99
        if rng.random() < 0.5:
            left_cats = left_cats + [extra]
        else:
            right_cats = right_cats + [extra]

    # Note: inner/outer joins with unused categories have a separate bug that persists in pandas 1.5.0.
    if how in ("left", "right") and rng.random() < 0.4:
        left = rng.sample(base, k=rng.randint(1, len(base)))
        right = rng.sample(base, k=rng.randint(1, len(base)))
    else:
        left = list(base)
        right = list(base)

    if rng.random() < 0.85:
        l_pos = {c: i for i, c in enumerate(left_cats)}
        left.sort(key=lambda x: l_pos[x])
    else:
        rng.shuffle(left)

    if rng.random() < 0.85:
        r_pos = {c: i for i, c in enumerate(right_cats)}
        right.sort(key=lambda x: r_pos[x])
    else:
        rng.shuffle(right)

    if not use_cats:
        left_cats = None
        right_cats = None

    return {
        "fn": fn, "how": how, "sort": sort, "ordered": ordered,
        "left": left, "right": right, "left_cats": left_cats, "right_cats": right_cats,
    }


def _mono_in_cats(seq, cats):
    pos = {c: i for i, c in enumerate(cats)}
    idx = [pos[x] for x in seq]
    return all(a <= b for a, b in zip(idx, idx[1:]))


def applies(p):
    lc, rc = p["left_cats"], p["right_cats"]
    if lc is None or rc is None:
        return False
    if p["ordered"]:
        return False
    if set(lc) != set(rc) or lc == rc:
        return False
    left, right = p["left"], p["right"]
    if not left or not right or left == right:
        return False
    if not (_mono_in_cats(left, lc) and _mono_in_cats(right, rc)):
        return False
    l_pos = {c: i for i, c in enumerate(lc)}
    r_pos = {c: i for i, c in enumerate(rc)}
    # Monotonic join compares raw category codes instead of labels.
    code_pairs = {(x, y) for x in left for y in right if l_pos[x] == r_pos[y]}
    label_pairs = {(x, x) for x in set(left) & set(right)}
    if code_pairs != label_pairs:
        return True
    if p["how"] == "outer":
        l_codes = {l_pos[x] for x in left}
        if any(lc[r_pos[y]] != y for y in right if r_pos[y] not in l_codes):
            return True
    return False


def workaround(p):
    import pandas as pd

    if p["left_cats"] is None:
        li = pd.Index(p["left"])
        ri = pd.Index(p["right"])
    else:
        li = pd.CategoricalIndex(p["left"], categories=p["left_cats"], ordered=p["ordered"])
        ri = pd.CategoricalIndex(p["right"], categories=p["right_cats"], ordered=p["ordered"])
        if set(p["left_cats"]) == set(p["right_cats"]) and p["left_cats"] != p["right_cats"]:
            ri = ri.reorder_categories(li.categories)

    if p["fn"] == "idx.join":
        res, lidx, ridx = li.join(ri, how=p["how"], return_indexers=True)
        out_l = [str(p["left"][i]) if i != -1 else "nan" for i in (range(len(li)) if lidx is None else lidx)]
        out_r = [str(p["right"][i]) if i != -1 else "nan" for i in (range(len(ri)) if ridx is None else ridx)]
        return sorted([[str(idx), l_val, r_val] for idx, l_val, r_val in zip(res.tolist(), out_l, out_r)])

    fn = p["fn"]
    if fn == "s.align":
        s1 = pd.Series([str(v) for v in p["left"]], index=li)
        s2 = pd.Series([str(v) for v in p["right"]], index=ri)
        a1, a2 = s1.align(s2, join=p["how"])
        return sorted([
            [str(idx), "nan" if pd.isna(v1) else str(v1), "nan" if pd.isna(v2) else str(v2)]
            for idx, v1, v2 in zip(a1.index.tolist(), a1.tolist(), a2.tolist())
        ])
    df1 = pd.DataFrame({"c1": [str(v) for v in p["left"]]}, index=li)
    df2 = pd.DataFrame({"c2": [str(v) for v in p["right"]]}, index=ri)
    if fn == "df.align":
        a1, a2 = df1.align(df2, join=p["how"], axis=0)
        return sorted([
            [str(idx), "nan" if pd.isna(v1) else str(v1), "nan" if pd.isna(v2) else str(v2)]
            for idx, v1, v2 in zip(a1.index.tolist(), a1["c1"].tolist(), a2["c2"].tolist())
        ])
    if fn == "merge":
        result = pd.merge(df1, df2, left_index=True, right_index=True, how=p["how"], sort=p["sort"])
    elif fn == "df.merge":
        result = df1.merge(df2, left_index=True, right_index=True, how=p["how"], sort=p["sort"])
    else:
        result = df1.join(df2, how=p["how"], sort=p["sort"])
    return sorted([[str(idx), "nan" if pd.isna(row["c1"]) else str(row["c1"]),
                    "nan" if pd.isna(row["c2"]) else str(row["c2"])] for idx, row in result.iterrows()])
