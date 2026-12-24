"""pandas 1.1.0-1.4.4: unordered CategoricalIndex joins align by category code instead of label when category orders differ."""


def cases():
    return [
        ("df.join left, two categories reversed", True,
         {"fn": "df.join", "how": "left", "sort": False, "ordered": False,
          "left": ["a", "b"], "right": ["b", "a"], "left_cats": ["a", "b"], "right_cats": ["b", "a"]}),
        ("df.join inner, non-lex left categories", True,
         {"fn": "df.join", "how": "inner", "sort": False, "ordered": False,
          "left": ["b", "a"], "right": ["a", "b"], "left_cats": ["b", "a"], "right_cats": ["a", "b"]}),
        ("df.join right, three categories rotated", True,
         {"fn": "df.join", "how": "right", "sort": True, "ordered": False,
          "left": ["x", "y", "z"], "right": ["z", "x", "y"],
          "left_cats": ["x", "y", "z"], "right_cats": ["z", "x", "y"]}),
        ("merge outer, three categories partial swap", True,
         {"fn": "merge", "how": "outer", "sort": False, "ordered": False,
          "left": ["a", "b", "c"], "right": ["a", "c", "b"],
          "left_cats": ["a", "b", "c"], "right_cats": ["a", "c", "b"]}),
        ("idx.join left, integer categories reversed", True,
         {"fn": "idx.join", "how": "left", "sort": False, "ordered": False,
          "left": [1, 2], "right": [2, 1], "left_cats": [1, 2], "right_cats": [2, 1]}),
        ("same category order", False,
         {"fn": "df.join", "how": "left", "sort": False, "ordered": False,
          "left": ["a", "b"], "right": ["b", "a"], "left_cats": ["a", "b"], "right_cats": ["a", "b"]}),
        ("different category sets", False,
         {"fn": "df.join", "how": "left", "sort": False, "ordered": False,
          "left": ["a", "b"], "right": ["b", "a"], "left_cats": ["a", "b"], "right_cats": ["b", "a", "c"]}),
        ("ordered CategoricalIndexes", False,
         {"fn": "df.join", "how": "left", "sort": False, "ordered": True,
          "left": ["a", "b"], "right": ["b", "a"], "left_cats": ["a", "b"], "right_cats": ["b", "a"]}),
        ("plain object index", False,
         {"fn": "df.join", "how": "left", "sort": False, "ordered": False,
          "left": ["a", "b"], "right": ["b", "a"], "left_cats": None, "right_cats": None}),
        ("right index not monotonic in its category order", False,
         {"fn": "df.join", "how": "left", "sort": False, "ordered": False,
          "left": ["a", "b"], "right": ["a", "b"], "left_cats": ["a", "b"], "right_cats": ["b", "a"]}),
    ]


def observed(p):
    import pandas as pd

    if p["left_cats"] is None:
        li = pd.Index(p["left"])
        ri = pd.Index(p["right"])
    else:
        li = pd.CategoricalIndex(p["left"], categories=p["left_cats"], ordered=p["ordered"])
        ri = pd.CategoricalIndex(p["right"], categories=p["right_cats"], ordered=p["ordered"])

    if p["fn"] == "idx.join":
        res, lidx, ridx = li.join(ri, how=p["how"], return_indexers=True)
        out_l = [str(p["left"][i]) if i != -1 else "nan" for i in (range(len(li)) if lidx is None else lidx)]
        out_r = [str(p["right"][i]) if i != -1 else "nan" for i in (range(len(ri)) if ridx is None else ridx)]
        return sorted([[str(idx), l, r] for idx, l, r in zip(res.tolist(), out_l, out_r)])

    df1 = pd.DataFrame({"c1": [str(v) for v in p["left"]]}, index=li)
    df2 = pd.DataFrame({"c2": [str(v) for v in p["right"]]}, index=ri)
    if p["fn"] == "merge":
        result = pd.merge(df1, df2, left_index=True, right_index=True, how=p["how"], sort=p["sort"])
    else:
        result = df1.join(df2, how=p["how"], sort=p["sort"])
    return sorted([[str(idx), "nan" if pd.isna(row["c1"]) else str(row["c1"]),
                    "nan" if pd.isna(row["c2"]) else str(row["c2"])] for idx, row in result.iterrows()])


def expected(p):
    how = p["how"]
    left = list(p["left"])
    right = list(p["right"])
    l_set, r_set = set(left), set(right)
    if how == "left":
        labels = left
    elif how == "right":
        labels = right
    elif how == "inner":
        labels = [x for x in left if x in r_set]
    else:
        labels = left + [x for x in right if x not in l_set]
    l_map = {v: str(v) for v in left}
    r_map = {v: str(v) for v in right}
    return sorted([[str(x), l_map.get(x, "nan"), r_map.get(x, "nan")] for x in labels])
