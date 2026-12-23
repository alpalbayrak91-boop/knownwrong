"""Grouped join_asof can return a right row with a null by value when no valid match exists."""


def cases():
    return [
        ("issue repro: nearest, own group has only a null key", True, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, 0]},
            "strategy": "nearest",
        }),
        ("backward, own group has only a null key", True, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, 0]},
            "strategy": "backward",
        }),
        ("nearest, left group absent and another group has a null key", True, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, None], "group": [None, 1]},
            "strategy": "nearest",
        }),
        ("nearest, left group absent and all right keys non-null", True, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, 2.0], "group": [None, 1]},
            "strategy": "nearest",
        }),
        ("null group present, but own group has a valid match", False, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, 2.0], "group": [None, 0]},
            "strategy": "nearest",
        }),
        ("no null group, own group has a valid match", False, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, 2.0], "group": [1, 0]},
            "strategy": "nearest",
        }),
        ("no null group and no match, so the result is null", False, {
            "left": {"index": [1], "key": [1.0], "group": [0]},
            "right": {"index": [2, 3], "key": [0.0, 2.0], "group": [1, 1]},
            "strategy": "nearest",
        }),
    ]


def observed(p):
    import polars as pl

    left = pl.DataFrame(p["left"])
    right = pl.DataFrame(p["right"])
    out = left.join_asof(right, on="key", by="group", strategy=p["strategy"])
    return out["index_right"].to_list()


def expected(p):
    # Polars documents join_asof as "similar to a left-join except that we match
    # on nearest key rather than equal keys", and `by` as "Join on these columns
    # before doing asof join". Thus only equal, non-null group values are eligible;
    # backward minimizes left_key - right_key over keys <= left_key, while nearest
    # minimizes absolute distance. There are no distance ties in these cases.
    left, right, strategy = p["left"], p["right"], p["strategy"]
    result = []
    for i in range(len(left["index"])):
        lk, lg = left["key"][i], left["group"][i]
        best = None
        for j in range(len(right["index"])):
            rg, rk = right["group"][j], right["key"][j]
            if rg is None or lg is None or rg != lg or rk is None:
                continue
            if strategy == "backward":
                if rk > lk:
                    continue
                distance = lk - rk
            else:
                distance = abs(rk - lk)
            if best is None or distance < best[0]:
                best = (distance, right["index"][j])
        result.append(None if best is None else best[1])
    return result
