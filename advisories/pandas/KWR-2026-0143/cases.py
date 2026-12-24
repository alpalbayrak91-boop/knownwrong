"""IntervalIndex.is_overlapping can invent an overlap when a non-empty interval precedes an empty one sharing its left endpoint."""


def cases():
    return [
        ("size 2, non-empty then empty, closed='right'", True,
         {"left": [5, 5], "right": [10, 5], "closed": "right"}),
        ("size 2, non-empty then empty, closed='left'", True,
         {"left": [5, 5], "right": [10, 5], "closed": "left"}),
        ("size 2, non-empty then empty, closed='neither'", True,
         {"left": [5, 5], "right": [10, 5], "closed": "neither"}),
        ("17 intervals, non-empty before empty at same left", True,
         {"left": [10, 15, 20, 25, 30, 35, 40, 45, 45, 50, 55, 60, 65, 70, 75, 80, 85],
          "right": [15, 20, 25, 30, 35, 40, 45, 50, 45, 55, 60, 65, 70, 75, 80, 85, 90],
          "closed": "right"}),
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
    # Two intervals overlap if they share a common point, including closed endpoints.
    # For closed in ('right', 'left', 'neither'), left == right is empty and shares no
    # point with any interval. For closed == 'both', [x, x] contains x.
    left, right, closed = p["left"], p["right"], p["closed"]
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            lo = max(left[i], left[j])
            hi = min(right[i], right[j])
            if lo < hi or (closed == "both" and lo == hi):
                return True
    return False
