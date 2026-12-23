"""A full .loc key silently selects nothing when a MultiIndex level contains tuples."""
from itertools import product


def cases():
    tuple_levels = [["a", "b", "c"], [[0, 1], [1, 0]], [0, 1]]
    return [
        ("full key, first tuple value", True,
         {"levels": tuple_levels, "key": ["a", [0, 1], 0]}),
        ("full key, second tuple value", True,
         {"levels": tuple_levels, "key": ["b", [1, 0], 1]}),
        ("full key, another first-level label", True,
         {"levels": tuple_levels, "key": ["c", [0, 1], 1]}),
        ("slice the tuple-valued level instead of giving a full key", False,
         {"levels": tuple_levels, "key": ["a", ":", 0]}),
        ("same partial slice with other labels", False,
         {"levels": tuple_levels, "key": ["b", ":", 1]}),
        ("full key with no tuple-valued level", False,
         {"levels": [["a", "b", "c"], [0, 1], [0, 1]], "key": ["b", 1, 0]}),
    ]


def as_tuple(value):
    return tuple(value) if isinstance(value, list) else value


def observed(p):
    import pandas as pd

    levels = [[as_tuple(v) for v in level] for level in p["levels"]]
    columns = pd.MultiIndex.from_product(levels)
    # Column i contains the value i, making the selected column labels observable
    # without returning pandas or numpy scalar objects.
    df = pd.DataFrame([list(range(len(columns)))], columns=columns)
    key = tuple(slice(None) if v == ":" else as_tuple(v) for v in p["key"])
    selection = df.loc[:, key]
    if isinstance(selection, pd.DataFrame):
        values = selection.iloc[0].tolist()
    else:
        values = selection.tolist()
    return [int(v) for v in values]


def expected(p):
    # from_product enumerates the cartesian product in level order. Since column i
    # contains i, the correct result is the positions matching every concrete key
    # component; ":" is a wildcard because that level was sliced.
    levels = [[as_tuple(v) for v in level] for level in p["levels"]]
    key = [as_tuple(v) for v in p["key"]]
    result = []
    for i, column in enumerate(product(*levels)):
        if all(k == ":" or k == value for k, value in zip(key, column)):
            result.append(i)
    return result
