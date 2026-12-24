"""pandas.merge_asof mismatches unordered categorical `by` columns with different category order."""


def cases():
    return [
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
        ("left_by/right_by reversed, nearest", True,
         {"left": [["a", "x", 1, 0], ["b", "x", 2, 1]],
          "right": [["a", "x", 1, 10], ["b", "x", 2, 20]],
          "left_cats": ["a", "b"], "right_cats": ["b", "a"],
          "by": ["c1", "c2"], "use_lr_by": True, "direction": "nearest"}),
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
        ("single by key, reversed categories", False,
         {"left": [["a", "x", 1, 0], ["b", "x", 1, 1]],
          "right": [["a", "x", 1, 10], ["b", "x", 1, 20]],
          "left_cats": ["a", "b"], "right_cats": ["b", "a"],
          "by": ["c1"], "direction": "forward"}),
    ]


def observed(p):
    import pandas as pd

    lcols = ["k1", "k2", "t", "v"] if p.get("use_lr_by") else ["c1", "c2", "t", "v"]
    rcols = ["m1", "m2", "t", "v"] if p.get("use_lr_by") else ["c1", "c2", "t", "v"]
    left = pd.DataFrame(p["left"], columns=lcols)
    right = pd.DataFrame(p["right"], columns=rcols)
    left[lcols[0]] = left[lcols[0]].astype(pd.CategoricalDtype(p["left_cats"]))
    right[rcols[0]] = right[rcols[0]].astype(pd.CategoricalDtype(p["right_cats"]))
    kw = {
        "on": "t",
        "direction": p["direction"],
        "suffixes": ("_left", "_right"),
        "allow_exact_matches": p.get("allow_exact_matches", True),
    }
    if p.get("tolerance") is not None:
        kw["tolerance"] = p["tolerance"]
    if p.get("use_lr_by"):
        kw["left_by"] = lcols[:len(p["by"])]
        kw["right_by"] = rcols[:len(p["by"])]
    else:
        kw["by"] = p["by"]
    out = pd.merge_asof(left, right, **kw)
    return [None if pd.isna(x) else float(x) for x in out["v_right"]]


def expected(p):
    by_idx = [["c1", "c2", "t", "v"].index(c) for c in p["by"]]
    t_idx = 2
    exact = p.get("allow_exact_matches", True)
    tol = p.get("tolerance")
    out = []
    for lrow in p["left"]:
        key = tuple(lrow[i] for i in by_idx)
        cands = [r for r in p["right"] if tuple(r[i] for i in by_idx) == key]
        if p["direction"] == "forward":
            cands = [r for r in cands if (r[t_idx] >= lrow[t_idx] if exact else r[t_idx] > lrow[t_idx])]
            if tol is not None:
                cands = [r for r in cands if r[t_idx] - lrow[t_idx] <= tol]
            best = min(cands, key=lambda r: r[t_idx]) if cands else None
        elif p["direction"] == "backward":
            cands = [r for r in cands if (r[t_idx] <= lrow[t_idx] if exact else r[t_idx] < lrow[t_idx])]
            if tol is not None:
                cands = [r for r in cands if lrow[t_idx] - r[t_idx] <= tol]
            best = max(cands, key=lambda r: r[t_idx]) if cands else None
        else:
            cands = [r for r in cands if (True if exact else r[t_idx] != lrow[t_idx])]
            if tol is not None:
                cands = [r for r in cands if abs(r[t_idx] - lrow[t_idx]) <= tol]
            best = min(cands, key=lambda r: (abs(r[t_idx] - lrow[t_idx]), r[t_idx])) if cands else None
        out.append(None if best is None else float(best[3]))
    return out
