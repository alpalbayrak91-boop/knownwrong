"""pandas.merge_asof matches the wrong group when categorical `by` columns have
equal categories in a different order on the left and right frames."""


def cases():
    return [
        # trigger: two by keys, categorical c1 with reversed category order
        ("reversed categories, forward", True,
         {"left": [["a", "x", 1, 0], ["a", "x", 1, 1], ["b", "x", 1, 2], ["b", "x", 1, 3]],
          "right": [["b", "x", 1, 0], ["b", "x", 2, 1]],
          "left_cats": ["a", "b"], "right_cats": ["b", "a"],
          "by": ["c1", "c2"], "direction": "forward"}),
        ("reversed categories, backward", True,
         {"left": [["a", "x", 1, 0], ["b", "x", 1, 1], ["b", "x", 3, 2]],
          "right": [["a", "x", 1, 10], ["b", "x", 2, 20]],
          "left_cats": ["a", "b"], "right_cats": ["b", "a"],
          "by": ["c1", "c2"], "direction": "backward"}),
        ("reversed categories, nearest", True,
         {"left": [["a", "x", 1, 0], ["b", "x", 1, 1]],
          "right": [["a", "x", 1, 10], ["b", "x", 1, 20]],
          "left_cats": ["a", "b"], "right_cats": ["b", "a"],
          "by": ["c1", "c2"], "direction": "nearest"}),
        # near misses: same categories in the same order
        ("same category order, forward", False,
         {"left": [["a", "x", 1, 0], ["a", "x", 1, 1], ["b", "x", 1, 2], ["b", "x", 1, 3]],
          "right": [["b", "x", 1, 0], ["b", "x", 2, 1]],
          "left_cats": ["a", "b"], "right_cats": ["a", "b"],
          "by": ["c1", "c2"], "direction": "forward"}),
        ("same category order, backward", False,
         {"left": [["a", "x", 1, 0], ["b", "x", 1, 1], ["b", "x", 3, 2]],
          "right": [["a", "x", 1, 10], ["b", "x", 2, 20]],
          "left_cats": ["a", "b"], "right_cats": ["a", "b"],
          "by": ["c1", "c2"], "direction": "backward"}),
        # near miss: only one by key, so the categorical code path is not used
        ("single by key, reversed categories", False,
         {"left": [["a", "x", 1, 0], ["b", "x", 1, 1]],
          "right": [["a", "x", 1, 10], ["b", "x", 1, 20]],
          "left_cats": ["a", "b"], "right_cats": ["b", "a"],
          "by": ["c1"], "direction": "forward"}),
    ]


def observed(p):
    import pandas as pd
    left = pd.DataFrame(p["left"], columns=["c1", "c2", "t", "v"])
    right = pd.DataFrame(p["right"], columns=["c1", "c2", "t", "v"])
    left["c1"] = left["c1"].astype(pd.CategoricalDtype(p["left_cats"]))
    right["c1"] = right["c1"].astype(pd.CategoricalDtype(p["right_cats"]))
    out = pd.merge_asof(left, right, by=p["by"], on="t", direction=p["direction"],
                        suffixes=("_left", "_right"))
    return [None if pd.isna(x) else float(x) for x in out["v_right"]]


def expected(p):
    # merge_asof matches each left row to the right row with the same values in every
    # `by` column and the closest `t` in the requested direction (forward: smallest
    # right t >= left t; backward: largest right t <= left t; nearest: smallest |dt|,
    # ties going to the earlier right row). The category *order* of the dtype is not
    # part of the matching key, only the category values are.
    by_idx = [["c1", "c2", "t", "v"].index(c) for c in p["by"]]
    t_idx = 2
    out = []
    for lrow in p["left"]:
        key = tuple(lrow[i] for i in by_idx)
        cands = [r for r in p["right"] if tuple(r[i] for i in by_idx) == key]
        if p["direction"] == "forward":
            cands = [r for r in cands if r[t_idx] >= lrow[t_idx]]
            best = min(cands, key=lambda r: r[t_idx]) if cands else None
        elif p["direction"] == "backward":
            cands = [r for r in cands if r[t_idx] <= lrow[t_idx]]
            best = max(cands, key=lambda r: r[t_idx]) if cands else None
        else:  # nearest
            best = min(cands, key=lambda r: (abs(r[t_idx] - lrow[t_idx]), r[t_idx])) if cands else None
        out.append(None if best is None else float(best[3]))
    return out
