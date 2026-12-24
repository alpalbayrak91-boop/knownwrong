import random


def sample(rng: random.Random):
    fn = rng.choice(["df.join", "merge", "idx.join"])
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

    # Optionally add an extra category to one side
    if rng.random() < 0.15:
        extra = "z_extra" if isinstance(base[0], str) else 99
        if rng.random() < 0.5:
            left_cats = left_cats + [extra]
        else:
            right_cats = right_cats + [extra]

    # Build labels in own category order (most of the time) or shuffled
    left = list(base)
    if rng.random() < 0.85:
        l_pos = {c: i for i, c in enumerate(left_cats)}
        left.sort(key=lambda x: l_pos[x])
    else:
        rng.shuffle(left)

    right = list(base)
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
    if not left or not right or set(left) != set(right):
        return False
    if not (_mono_in_cats(left, lc) and _mono_in_cats(right, rc)):
        return False
    # Bug attaches values by position instead of label; only produces a wrong
    # result when the two sequences are not already in the same order.
    return left != right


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
        return sorted([[str(idx), l, r] for idx, l, r in zip(res.tolist(), out_l, out_r)])

    df1 = pd.DataFrame({"c1": p["left"]}, index=li)
    df2 = pd.DataFrame({"c2": p["right"]}, index=ri)
    if p["fn"] == "merge":
        result = pd.merge(df1, df2, left_index=True, right_index=True, how=p["how"], sort=p["sort"])
    else:
        result = df1.join(df2, how=p["how"], sort=p["sort"])
    return sorted([[str(idx), str(row["c1"]), str(row["c2"])] for idx, row in result.iterrows()])
