"""polars: optimized head(3) after a full join with left_right ordering drops a join row."""


def cases():
    return [
        ("full join, head 3", True,
         {"left": {"a": [1, 0, 1, 0], "v": [10, 20, 30, 40]},
          "right": {"a": [0, 1, 0], "jx": [9, 8, 7]},
          "how": "full", "n": 3}),
        ("full join, head 3, unmatched right row", True,
         {"left": {"a": [1, 0, 1, 0], "v": [10, 20, 30, 40]},
          "right": {"a": [0, 1, 0, 5], "jx": [9, 8, 7, 6]},
          "how": "full", "n": 3}),
        ("full join, head 3, different payloads", True,
         {"left": {"a": [1, 0, 1, 0], "v": [100, 200, 300, 400]},
          "right": {"a": [0, 1, 0], "jx": [90, 80, 70]},
          "how": "full", "n": 3}),
        ("full join, head 4", False,
         {"left": {"a": [1, 0, 1, 0], "v": [10, 20, 30, 40]},
          "right": {"a": [0, 1, 0], "jx": [9, 8, 7]},
          "how": "full", "n": 4}),
        ("inner join, head 3", False,
         {"left": {"a": [1, 0, 1, 0], "v": [10, 20, 30, 40]},
          "right": {"a": [0, 1, 0], "jx": [9, 8, 7]},
          "how": "inner", "n": 3}),
        ("left join, head 3", False,
         {"left": {"a": [1, 0, 1, 0], "v": [10, 20, 30, 40]},
          "right": {"a": [0, 1, 0], "jx": [9, 8, 7]},
          "how": "left", "n": 3}),
    ]


def observed(p):
    import polars as pl
    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    q = left.join(
        right, on="a", how=p["how"], maintain_order="left_right"
    ).head(p["n"])
    df = q.collect()
    return [df["v"].to_list(), df["jx"].to_list()]


def expected(p):
    # The documented rule for maintain_order="left_right" is to "maintain the
    # order of the left and right frames". Thus each left row contributes its
    # matches in right-frame order; a full join appends unmatched right rows.
    # head(n) takes a prefix of that sequence.
    la, lv = p["left"]["a"], p["left"]["v"]
    ra, rj = p["right"]["a"], p["right"]["jx"]
    rows = []
    matched_right = set()
    for i, key in enumerate(la):
        hits = [j for j, rk in enumerate(ra) if rk == key]
        if hits:
            for j in hits:
                rows.append((lv[i], rj[j]))
                matched_right.add(j)
        elif p["how"] in ("full", "left"):
            rows.append((lv[i], None))
    if p["how"] == "full":
        for j, key in enumerate(ra):
            if j not in matched_right:
                rows.append((None, rj[j]))
    rows = rows[:p["n"]]
    return [[r[0] for r in rows], [r[1] for r in rows]]
