"""MultiIndex equality with a full tuple label can silently miss the matching row."""


def cases():
    return [
        (
            "two rows, matching tuple is second",
            True,
            {
                "items": [("x", 1), ("y", 2)],
                "probe": ("y", 2),
                "tupleize_cols": True,
            },
        ),
        (
            "two rows, matching tuple is first",
            True,
            {
                "items": [("a", "b"), ("b", "c")],
                "probe": ("a", "b"),
                "tupleize_cols": True,
            },
        ),
        (
            "three rows and three levels, matching tuple is last",
            True,
            {
                "items": [("a", 1, "x"), ("b", 2, "y"), ("c", 3, "z")],
                "probe": ("c", 3, "z"),
                "tupleize_cols": True,
            },
        ),
        (
            "same MultiIndex shape, but the tuple label is absent",
            False,
            {
                "items": [("x", 1), ("y", 2)],
                "probe": ("z", 9),
                "tupleize_cols": True,
            },
        ),
        (
            "plain object Index of tuples rather than a MultiIndex",
            False,
            {
                "items": [("x", 1), ("y", 2)],
                "probe": ("y", 2),
                "tupleize_cols": False,
            },
        ),
        (
            "MultiIndex compared with a non-tuple scalar",
            False,
            {
                "items": [("x", 1), ("y", 2)],
                "probe": "y",
                "tupleize_cols": True,
            },
        ),
    ]


def observed(p):
    import pandas as pd

    idx = pd.Index(p["items"], tupleize_cols=p["tupleize_cols"])
    return [bool(value) for value in (idx == p["probe"])]


def expected(p):
    # Index equality is elementwise over the stored labels. A complete tuple is
    # one MultiIndex label, not a sequence of per-row operands, so ordinary
    # Python equality against each whole label gives the correct mask.
    return [label == p["probe"] for label in p["items"]]
