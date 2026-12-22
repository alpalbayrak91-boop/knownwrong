"""IntervalIndex.is_overlapping can invent an overlap when an interval is empty."""


def cases():
    a = [10, 15, 20, 25, 30, 35, 40, 45, 45, 50, 55, 60, 65, 70, 75, 80, 85]
    b = [15, 20, 25, 30, 35, 40, 45, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90]

    def shifted(amount):
        return {
            "left": [x + amount for x in a],
            "right": [x + amount for x in b],
        }

    duplicate_left = a.copy()
    duplicate_left[7] = duplicate_left[6]  # a second (40, 45], really overlapping

    return [
        ("17 intervals with an empty 8th interval", True, shifted(0)),
        ("same layout, endpoints shifted by 100", True, shifted(100)),
        ("same layout, endpoints shifted by -5", True, shifted(-5)),
        # Removing either end changes the old interval-tree layout; these were
        # already correct on the affected release.
        ("first interval removed", False, {"left": a[1:], "right": b[1:]}),
        ("last interval removed", False, {"left": a[:-1], "right": b[:-1]}),
        # Same 17-element layout, but now there is a genuine overlap to find.
        ("empty interval replaced by a real duplicate", False,
         {"left": duplicate_left, "right": b}),
    ]


def observed(p):
    import pandas as pd
    idx = pd.IntervalIndex.from_arrays(p["left"], p["right"])
    return bool(idx.is_overlapping)


def expected(p):
    # The documentation says: "Two intervals overlap if they share a common
    # point, including closed endpoints. Intervals that only have an open
    # endpoint in common do not overlap." from_arrays defaults to
    # closed="right", so each interval is (left, right]; left == right is empty.
    # Two such intervals have a common point exactly when the intersection's
    # lower endpoint is strictly below its upper endpoint.
    left, right = p["left"], p["right"]
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            if max(left[i], left[j]) < min(right[i], right[j]):
                return True
    return False
