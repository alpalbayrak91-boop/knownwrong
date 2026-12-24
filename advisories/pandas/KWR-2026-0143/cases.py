"""IntervalIndex.is_overlapping can invent an overlap when an empty and non-empty interval share a left endpoint."""


def cases():
    return [
        ("size 2, non-empty then empty, closed='right'", True,
         {"left": [5, 5], "right": [10, 5], "closed": "right"}),
        ("size 2, non-empty then empty, closed='left'", True,
         {"left": [5, 5], "right": [10, 5], "closed": "left"}),
        ("size 2, non-empty then empty, closed='neither'", True,
         {"left": [5, 5], "right": [10, 5], "closed": "neither"}),
        ("size 2, empty then non-empty, closed='right'", False,
         {"left": [5, 5], "right": [5, 10], "closed": "right"}),
        ("size 2, empty then non-empty, closed='left'", False,
         {"left": [5, 5], "right": [5, 10], "closed": "left"}),
        ("size 2, non-empty then empty, closed='both' (real overlap)", False,
         {"left": [5, 5], "right": [10, 5], "closed": "both"}),
        ("size 2, genuinely overlapping non-empty intervals", False,
         {"left": [5, 5], "right": [8, 10], "closed": "right"}),
    ]


def observed(p):
    import pandas as pd

    idx = pd.IntervalIndex.from_arrays(p["left"], p["right"], closed=p["closed"])
    return bool(idx.is_overlapping)


def expected(p):
    # Matches pandas's definition of IntervalIndex.is_overlapping: after sorting by
    # (left, right), adjacent intervals overlap when left[i+1] < right[i]
    # (or <= for closed='both'). Empty intervals strictly inside a non-empty one
    # also satisfy left[i+1] < right[i] in pandas 2.0+.
    pairs = sorted(zip(p["left"], p["right"]))
    closed = p["closed"]
    for i in range(len(pairs) - 1):
        if pairs[i + 1][0] < pairs[i][1]:
            return True
        if closed == "both" and pairs[i + 1][0] == pairs[i][1]:
            return True
    return False
