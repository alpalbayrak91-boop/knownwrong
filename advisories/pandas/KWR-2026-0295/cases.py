"""DataFrame.loc and MultiIndex.get_locs miss matches when a tuple key indexes a tuple-valued MultiIndex level."""
from itertools import product


def cases():
    l3_mid = [["a", "b"], [[0, 1], [1, 0]], [0, 1]]
    l2_l0 = [[[0, 1], [1, 0]], ["x", "y"]]
    l2_l1 = [["a", "b"], [[2, 3], [3, 2]]]
    return [
        ("columns 3-level read, middle tuple level, full key", True,
         {"op": "df_cols", "levels": l3_mid, "key": ["a", [0, 1], 0]}),
        ("rows 2-level read, last tuple level, full key", True,
         {"op": "df_rows", "levels": l2_l1, "key": ["b", [3, 2]]}),
        ("columns 3-level read, partial tuple key", True,
         {"op": "df_cols", "levels": l3_mid, "key": ["b", [1, 0]]}),
        ("MultiIndex.get_locs, 2-level with tuple at level 0", True,
         {"op": "get_locs", "levels": l2_l0, "key": [[0, 1], "y"]}),
        ("rows 3-level write, slice on level 0 + tuple on level 1", True,
         {"op": "df_set_rows", "levels": l3_mid, "key": [":", [0, 1], 1]}),
        ("columns 3-level write, tuple on level 1 + slice on level 2", True,
         {"op": "df_set_cols", "levels": l3_mid, "key": ["a", [0, 1], ":"]}),
        ("rows 2-level write without slice in key uses get_loc", False,
         {"op": "df_set_rows", "levels": l2_l1, "key": ["b", [3, 2]]}),
        ("slice over the tuple-valued level", False,
         {"op": "df_cols", "levels": l3_mid, "key": ["a", ":", 0]}),
        ("partial key stopping before the tuple-valued level", False,
         {"op": "df_rows", "levels": l2_l1, "key": ["a", ":"]}),
        ("no tuple-valued level", False,
         {"op": "df_cols", "levels": [["a", "b"], [0, 1], [0, 1]], "key": ["b", 1, 0]}),
    ]


def _as_tuple(value):
    return tuple(value) if isinstance(value, list) else value


def observed(p):
    import pandas as pd

    levels = [[_as_tuple(v) for v in level] for level in p["levels"]]
    mi = pd.MultiIndex.from_product(levels)
    key = tuple(slice(None) if v == ":" else _as_tuple(v) for v in p["key"])

    if p["op"] == "get_locs":
        return [int(v) for v in mi.get_locs(key).tolist()]
    if p["op"] == "df_cols":
        df = pd.DataFrame([list(range(len(mi)))], columns=mi)
        sel = df.loc[:, key]
        vals = sel.iloc[0].tolist() if isinstance(sel, pd.DataFrame) else sel.tolist()
        return [int(v) for v in vals]
    if p["op"] == "df_rows":
        df = pd.DataFrame({"v": list(range(len(mi)))}, index=mi)
        sel = df.loc[key, :]
        vals = sel["v"].tolist() if isinstance(sel, pd.DataFrame) else [sel["v"]]
        return [int(v) for v in vals]
    if p["op"] == "df_set_cols":
        df = pd.DataFrame([list(range(len(mi)))], columns=mi)
        df.loc[:, key] = 99
        return [int(v) for v in df.iloc[0].tolist()]
    df = pd.DataFrame({"v": list(range(len(mi)))}, index=mi)
    df.loc[key, "v"] = 99
    return [int(v) for v in df["v"].tolist()]


def expected(p):
    levels = [[_as_tuple(v) for v in level] for level in p["levels"]]
    key = [_as_tuple(v) for v in p["key"]]
    matches = [
        i for i, entry in enumerate(product(*levels))
        if all(k == ":" or k == value for k, value in zip(key, entry))
    ]
    if p["op"] in ("df_set_rows", "df_set_cols"):
        total = 1
        for lvl in levels:
            total *= len(lvl)
        hit = set(matches)
        return [99 if i in hit else i for i in range(total)]
    return matches
