"""A cached non-unique flag leaks into unique slices of a pandas Index (GH#57911)."""


def cases():
    return [
        (
            "primed non-unique base, original example",
            True,
            {"values": [1, 1, 2, 3, 4], "start": 2, "prime": True},
        ),
        (
            "primed non-unique base, longer unique tail",
            True,
            {"values": [5, 5, 6, 7, 8, 9], "start": 3, "prime": True},
        ),
        (
            "primed non-unique base, slice starts at second duplicate",
            True,
            {"values": [1, 2, 2, 3, 4], "start": 2, "prime": True},
        ),
        (
            "primed non-unique base, tail still has duplicates",
            False,
            {"values": [1, 1, 2, 2, 3], "start": 2, "prime": True},
        ),
        (
            "primed unique base, unique tail",
            False,
            {"values": [1, 2, 3, 4], "start": 2, "prime": True},
        ),
        (
            "unprimed non-unique base, unique tail",
            False,
            {"values": [1, 1, 2, 3, 4], "start": 2, "prime": False},
        ),
    ]


def observed(p):
    import pandas as pd

    index = pd.Index(p["values"])
    if p["prime"]:
        # Populate the base Index's public uniqueness cache before slicing.
        bool(index.is_unique)
    sliced = index[p["start"]:].copy()
    return bool(sliced.is_unique)


def expected(p):
    # pandas documents is_unique as "True if the index has no duplicate values".
    # Slicing, copying, and any cache on the base Index do not change that rule.
    sliced = p["values"][p["start"]:]
    return len(sliced) == len(set(sliced))
