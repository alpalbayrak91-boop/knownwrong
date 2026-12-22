"""Unsorted MultiIndex levels make DataFrame.to_xarray() mislabel values."""


def cases():
    return [
        ("first level unsorted", True, {
            "levels": [["b", "a"], ["foo"]],
            "codes": [[0, 1], [0, 0]],
            "values": [[0, 1], [2, 3]],
            "queries": [["a", "foo"], ["b", "foo"]],
        }),
        ("second level unsorted", True, {
            "levels": [["x"], ["q", "p"]],
            "codes": [[0, 0], [0, 1]],
            "values": [[10, 11], [20, 21]],
            "queries": [["x", "p"], ["x", "q"]],
        }),
        ("middle of three levels unsorted", True, {
            "levels": [["u"], ["m", "k"], ["z"]],
            "codes": [[0, 0], [0, 1], [0, 0]],
            "values": [[1, 2], [3, 4]],
            "queries": [["u", "k", "z"], ["u", "m", "z"]],
        }),
        ("sorted first level, same logical row order", False, {
            "levels": [["a", "b"], ["foo"]],
            "codes": [[1, 0], [0, 0]],
            "values": [[0, 1], [2, 3]],
            "queries": [["a", "foo"], ["b", "foo"]],
        }),
        ("sorted second level, same logical row order", False, {
            "levels": [["x"], ["p", "q"]],
            "codes": [[0, 0], [1, 0]],
            "values": [[10, 11], [20, 21]],
            "queries": [["x", "p"], ["x", "q"]],
        }),
        ("sorted middle level, same logical row order", False, {
            "levels": [["u"], ["k", "m"], ["z"]],
            "codes": [[0, 0], [1, 0], [0, 0]],
            "values": [[1, 2], [3, 4]],
            "queries": [["u", "k", "z"], ["u", "m", "z"]],
        }),
    ]


def expected(p):
    # A row's full MultiIndex key, rather than its codes or storage order,
    # identifies its values. Rebuild that key-to-row mapping and answer the
    # same label queries as observed(); conversion may reorder axes, but it
    # must preserve this mapping.
    table = {}
    for row_number, row_values in enumerate(p["values"]):
        key = tuple(
            p["levels"][axis][p["codes"][axis][row_number]]
            for axis in range(len(p["levels"]))
        )
        table[key] = row_values
    return [list(table[tuple(query)]) for query in p["queries"]]


def observed(p):
    import pandas as pd

    names = ["lev%d" % i for i in range(len(p["levels"]))]
    index = pd.MultiIndex(
        levels=p["levels"], codes=p["codes"], names=names
    )
    columns = ["C%d" % i for i in range(len(p["values"][0]))]
    frame = pd.DataFrame(p["values"], index=index, columns=columns)
    dataset = frame.to_xarray()

    result = []
    for query in p["queries"]:
        selection = dict(zip(names, query))
        result.append([
            int(dataset[column].sel(selection).values.item())
            for column in columns
        ])
    return result
