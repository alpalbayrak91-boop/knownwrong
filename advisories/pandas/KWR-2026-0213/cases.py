"""DataFrame.join(list_of_frames_or_series) ignores sort=True for left/right and leaves outer unsorted when sort=False."""


def cases():
    return [
        ("a.join([b, c]) outer, descending int index", True,
         {"how": "outer", "sort": False, "kind": "frame",
          "a": {"index": [3, 2, 1, 0], "cols": ["x", "y"]},
          "others": [{"index": [3, 1], "cols": ["z"]},
                     {"index": [3, 1], "cols": ["w"]}]}),
        ("a.join([b]) outer, string index, 1 other", True,
         {"how": "outer", "sort": False, "kind": "frame",
          "a": {"index": ["c", "a"], "cols": ["x"]},
          "others": [{"index": ["b", "a"], "cols": ["y"]}]}),
        ("a.join([s]) left, sort=True, Series", True,
         {"how": "left", "sort": True, "kind": "series",
          "a": {"index": [1, 0, 2], "cols": ["x"]},
          "others": [{"index": [2, 0, 1], "cols": ["y"]}]}),
        ("a.join([b]) left, sort=True, non-unique index", True,
         {"how": "left", "sort": True, "kind": "frame",
          "a": {"index": [3, 0, 0], "cols": ["x"]},
          "others": [{"index": [2, 0, 1], "cols": ["y"]}]}),
        ("a.join([b]) right, sort=True, non-unique index", True,
         {"how": "right", "sort": True, "kind": "frame",
          "a": {"index": [3, 0, 0], "cols": ["x"]},
          "others": [{"index": [2, 0, 1], "cols": ["y"]}]}),
        ("same unsorted outer join, explicit sort=True", False,
         {"how": "outer", "sort": True, "kind": "frame",
          "a": {"index": [3, 2, 1, 0], "cols": ["x", "y"]},
          "others": [{"index": [3, 1], "cols": ["z"]},
                     {"index": [3, 1], "cols": ["w"]}]}),
        ("list of frames, inner join, sort=False", False,
         {"how": "inner", "sort": False, "kind": "frame",
          "a": {"index": [3, 2, 1, 0], "cols": ["x", "y"]},
          "others": [{"index": [3, 1], "cols": ["z"]},
                     {"index": [3, 1], "cols": ["w"]}]}),
        ("list outer join, first-seen union already sorted", False,
         {"how": "outer", "sort": False, "kind": "frame",
          "a": {"index": [0, 1, 2, 3], "cols": ["x", "y"]},
          "others": [{"index": [1, 3], "cols": ["z"]},
                     {"index": [1, 3], "cols": ["w"]}]}),
    ]


def _is_all_unique(p):
    return all(len(set(idx)) == len(idx) for idx in [p["a"]["index"]] + [o["index"] for o in p["others"]])


def observed(p):
    import pandas as pd

    frame = pd.DataFrame(1.0, index=p["a"]["index"], columns=p["a"]["cols"])
    if p.get("kind") == "series":
        others = [pd.Series(2.0, index=o["index"], name=o["cols"][0]) for o in p["others"]]
    else:
        others = [pd.DataFrame(2.0, index=o["index"], columns=o["cols"]) for o in p["others"]]
    result = frame.join(others, how=p["how"], sort=p["sort"])
    out = [str(label) for label in result.index]
    if p["how"] == "inner" and not p["sort"] and not _is_all_unique(p):
        return sorted(out)
    return out


def expected(p):
    a_idx = list(p["a"]["index"])
    o_idxs = [list(o["index"]) for o in p["others"]]
    all_idxs = [a_idx] + o_idxs
    how = p["how"]
    sort = p["sort"]

    if how == "outer":
        # Compute outer join label multiplicities
        counts = {}
        for idx in all_idxs:
            c = {}
            for k in idx:
                c[k] = c.get(k, 0) + 1
            for k, v in c.items():
                counts[k] = counts.get(k, 1) * v
        labels = []
        for k in sorted(counts):
            labels.extend([k] * counts[k])
        return [str(x) for x in labels]

    if how == "inner":
        sets = [set(idx) for idx in all_idxs]
        common = set.intersection(*sets)
        counts = {}
        for idx in o_idxs:
            c = {}
            for k in idx:
                c[k] = c.get(k, 0) + 1
            for k in common:
                counts[k] = counts.get(k, 1) * c[k]
        labels = []
        for k in a_idx:
            if k in common:
                labels.extend([k] * counts[k])
        if sort:
            labels.sort()
        out = [str(x) for x in labels]
        if not sort and not _is_all_unique(p):
            return sorted(out)
        return out

    if how == "left":
        o_counts = []
        for idx in o_idxs:
            c = {}
            for k in idx:
                c[k] = c.get(k, 0) + 1
            o_counts.append(c)
        labels = []
        for k in a_idx:
            mult = 1
            for c in o_counts:
                mult *= max(1, c.get(k, 0))
            labels.extend([k] * mult)
        if sort:
            labels.sort()
        return [str(x) for x in labels]

    # how == "right" (sequential pairwise right joins)
    cur = a_idx
    for o_idx in o_idxs:
        c = {}
        for k in cur:
            c[k] = c.get(k, 0) + 1
        nxt = []
        for k in o_idx:
            nxt.extend([k] * max(1, c.get(k, 0)))
        cur = nxt
    if sort:
        cur.sort()
    return [str(x) for x in cur]
