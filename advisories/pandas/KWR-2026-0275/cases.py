"""List-like .loc and Series[key] misread level-0 codes when MultiIndex level 0 is a CategoricalIndex (GH#72206)."""


def cases():
    return [
        ("Series.loc get, unused earlier category", True,
         {"op": "s_loc_get", "box": "list", "categorical": True, "scalar": False,
          "levels0": ["b", "c", "d"], "categories": ["a", "b", "c", "d"],
          "data": [20, 30, 40], "key": ["b", "c"], "set_val": 99}),
        ("DataFrame.loc get, all categories present in permuted order", True,
         {"op": "df_loc_get", "box": "index", "categorical": True, "scalar": False,
          "levels0": ["a", "b", "c"], "categories": ["c", "a", "b"],
          "data": [10, 20, 30], "key": ["b", "a"], "set_val": 99}),
        ("Series.loc set, integer categories with unused earlier category", True,
         {"op": "s_loc_set", "box": "ndarray", "categorical": True, "scalar": False,
          "levels0": [20, 30, 40], "categories": [10, 20, 30, 40],
          "data": [200, 300, 400], "key": [20], "set_val": 999}),
        ("DataFrame.loc columns MultiIndex get", True,
         {"op": "df_cols_get", "box": "list", "categorical": True, "scalar": False,
          "levels0": ["b", "c", "d"], "categories": ["a", "b", "c", "d"],
          "data": [20, 30, 40], "key": ["b"], "set_val": 99}),
        ("Series[key] get with permuted categories", True,
         {"op": "s_item_get", "box": "list", "categorical": True, "scalar": False,
          "levels0": ["a", "b", "c"], "categories": ["b", "c", "a"],
          "data": [10, 20, 30], "key": ["a"], "set_val": 99}),
        ("DataFrame.loc columns MultiIndex set", True,
         {"op": "df_cols_set", "box": "list", "categorical": True, "scalar": False,
          "levels0": ["b", "c", "d"], "categories": ["a", "b", "c", "d"],
          "data": [20, 30, 40], "key": ["b"], "set_val": 99}),
        ("scalar .loc lookup on same CategoricalIndex", False,
         {"op": "s_loc_get", "box": "list", "categorical": True, "scalar": True,
          "levels0": ["b", "c", "d"], "categories": ["a", "b", "c", "d"],
          "data": [20, 30, 40], "key": ["b"], "set_val": 99}),
        ("unused category is at the end (positions still align)", False,
         {"op": "df_loc_get", "box": "list", "categorical": True, "scalar": False,
          "levels0": ["a", "b", "c"], "categories": ["a", "b", "c", "d"],
          "data": [10, 20, 30], "key": ["a", "b"], "set_val": 99}),
        ("queried label sits before the dropped middle category", False,
         {"op": "s_loc_get", "box": "ndarray", "categorical": True, "scalar": False,
          "levels0": ["a", "c", "d"], "categories": ["a", "b", "c", "d"],
          "data": [10, 30, 40], "key": ["a"], "set_val": 99}),
        ("plain Index instead of CategoricalIndex", False,
         {"op": "df_loc_set", "box": "list", "categorical": False, "scalar": False,
          "levels0": ["b", "c", "d"], "categories": ["a", "b", "c", "d"],
          "data": [20, 30, 40], "key": ["b"], "set_val": 99}),
    ]


def _wrap_key(p):
    import numpy as np
    import pandas as pd

    if p.get("scalar"):
        return p["key"][0]
    if p["box"] == "ndarray":
        return np.array(p["key"])
    if p["box"] == "index":
        return pd.Index(p["key"])
    return list(p["key"])


def observed(p):
    import pandas as pd

    lev0 = pd.CategoricalIndex(p["levels0"], categories=p["categories"]) if p["categorical"] else pd.Index(p["levels0"])
    pos = list(range(len(p["levels0"])))
    mi = pd.MultiIndex(levels=[lev0, pos], codes=[pos, pos], names=["p", "x"])
    key = _wrap_key(p)
    op = p["op"]

    if op == "s_loc_get":
        s = pd.Series(p["data"], index=mi)
        return [int(v) for v in s.loc[key].tolist()]
    if op == "s_item_get":
        s = pd.Series(p["data"], index=mi)
        return [int(v) for v in s[key].tolist()]
    if op == "s_loc_set":
        s = pd.Series(p["data"], index=mi)
        s.loc[key] = p["set_val"]
        return [int(v) for v in s.tolist()]
    if op == "df_loc_get":
        df = pd.DataFrame({"v": p["data"]}, index=mi)
        return [int(v) for v in df.loc[key, "v"].tolist()]
    if op == "df_cols_get":
        df = pd.DataFrame([p["data"]], columns=mi)
        return [int(v) for v in df.loc[:, key].iloc[0].tolist()]
    if op == "df_cols_set":
        df = pd.DataFrame([p["data"]], columns=mi)
        df.loc[:, key] = p["set_val"]
        return [int(v) for v in df.iloc[0].tolist()]
    df = pd.DataFrame({"v": p["data"]}, index=mi)
    df.loc[key, "v"] = p["set_val"]
    return [int(v) for v in df["v"].tolist()]


def expected(p):
    lev = p["levels0"]
    data = list(p["data"])
    if p["op"] in ("s_loc_set", "df_loc_set", "df_cols_set"):
        targets = {p["key"][0]} if p.get("scalar") else set(p["key"])
        return [p["set_val"] if lbl in targets else val for lbl, val in zip(lev, data)]
    if p.get("scalar"):
        k0 = p["key"][0]
        return [val for lbl, val in zip(lev, data) if lbl == k0]
    by_lbl = dict(zip(lev, data))
    return [by_lbl[k] for k in p["key"]]
