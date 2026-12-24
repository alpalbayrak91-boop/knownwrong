"""MultiIndex == and != with a present tuple label silently misclassify matching rows when len(tuple) == len(idx)."""


def cases():
    return [
        (
            "pd.Index 2x2, == with present second tuple",
            True,
            {
                "builder": "index",
                "op": "eq",
                "reflected": False,
                "items": [["x", 1], ["y", 2]],
                "probe": ["y", 2],
            },
        ),
        (
            "MultiIndex.from_tuples 2x2, != with present first tuple",
            True,
            {
                "builder": "from_tuples",
                "op": "ne",
                "reflected": False,
                "items": [["a", "b"], ["b", "c"]],
                "probe": ["a", "b"],
            },
        ),
        (
            "MultiIndex.from_arrays 3x3, reflected probe == idx",
            True,
            {
                "builder": "from_arrays",
                "op": "eq",
                "reflected": True,
                "items": [["a", 1, "x"], ["b", 2, "y"], ["c", 3, "z"]],
                "probe": ["c", 3, "z"],
            },
        ),
        (
            "df.set_index.index 2x2 with duplicate matching rows, !=",
            True,
            {
                "builder": "df_index",
                "op": "ne",
                "reflected": True,
                "items": [[10, 20], [10, 20]],
                "probe": [10, 20],
            },
        ),
        (
            "same 2x2 MultiIndex shape, but tuple label is absent",
            False,
            {
                "builder": "from_tuples",
                "op": "eq",
                "reflected": False,
                "items": [["x", 1], ["y", 2]],
                "probe": ["z", 9],
            },
        ),
        (
            "plain object Index of tuples (tupleize_cols=False)",
            False,
            {
                "builder": "plain_tuple_index",
                "op": "eq",
                "reflected": False,
                "items": [["x", 1], ["y", 2]],
                "probe": ["y", 2],
            },
        ),
        (
            "MultiIndex compared with a non-tuple string scalar",
            False,
            {
                "builder": "from_tuples",
                "op": "ne",
                "reflected": False,
                "items": [["x", "u"], ["y", "v"]],
                "probe": "y",
            },
        ),
    ]


def _build_index(pd, builder, tuples):
    if builder == "index":
        return pd.Index(tuples, tupleize_cols=True)
    if builder == "from_tuples":
        return pd.MultiIndex.from_tuples(tuples)
    if builder == "from_arrays":
        nlevels = len(tuples[0])
        arrays = [[row[j] for row in tuples] for j in range(nlevels)]
        return pd.MultiIndex.from_arrays(arrays)
    if builder == "df_index":
        nlevels = len(tuples[0])
        cols = {f"c{j}": [row[j] for row in tuples] for j in range(nlevels)}
        return pd.DataFrame(cols).set_index(list(cols.keys())).index
    return pd.Index(tuples, tupleize_cols=False)


def observed(p):
    import pandas as pd

    tuples = [tuple(row) for row in p["items"]]
    probe = tuple(p["probe"]) if isinstance(p["probe"], list) else p["probe"]
    idx = _build_index(pd, p["builder"], tuples)
    if p["op"] == "eq":
        mask = (probe == idx) if p["reflected"] else (idx == probe)
    else:
        mask = (probe != idx) if p["reflected"] else (idx != probe)
    return [bool(value) for value in mask]


def expected(p):
    tuples = [tuple(row) for row in p["items"]]
    probe = tuple(p["probe"]) if isinstance(p["probe"], list) else p["probe"]
    if p["op"] == "eq":
        return [label == probe for label in tuples]
    return [label != probe for label in tuples]
