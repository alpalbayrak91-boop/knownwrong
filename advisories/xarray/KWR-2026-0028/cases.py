"""Unsorted MultiIndex levels make xarray conversion mislabel values."""


def cases():
    return [
        ("df.to_xarray: first level unsorted", True, {
            "api": "df.to_xarray",
            "levels": [["b", "a"], ["foo"]],
            "codes": [[0, 1], [0, 0]],
            "values": [[10, 11], [20, 21]],
            "queries": [["a", "foo"], ["b", "foo"]],
        }),
        ("ds.from_dataframe: second level unsorted, incomplete grid", True, {
            "api": "ds.from_dataframe",
            "levels": [["x", "y"], ["q", "p"]],
            "codes": [[0, 0, 1], [0, 1, 0]],
            "values": [[1, 2], [3, 4], [5, 6]],
            "queries": [["x", "p"], ["x", "q"], ["y", "q"]],
        }),
        ("da.from_series: middle of three levels unsorted, rows sorted", True, {
            "api": "da.from_series",
            "levels": [["u"], ["m", "k"], ["z"]],
            "codes": [[0, 0], [1, 0], [0, 0]],
            "values": [[100], [200]],
            "queries": [["u", "k", "z"], ["u", "m", "z"]],
        }),
        ("s.to_xarray: numeric level unsorted", True, {
            "api": "s.to_xarray",
            "levels": [[20, 10], [0, 1]],
            "codes": [[0, 1, 0], [0, 0, 1]],
            "values": [[7], [8], [9]],
            "queries": [[10, 0], [20, 0], [20, 1]],
        }),
        ("df.to_xarray: sorted levels, unsorted row order", False, {
            "api": "df.to_xarray",
            "levels": [["a", "b"], ["foo"]],
            "codes": [[1, 0], [0, 0]],
            "values": [[10, 11], [20, 21]],
            "queries": [["a", "foo"], ["b", "foo"]],
        }),
        ("ds.from_dataframe: unused label makes level unsorted but used labels sorted", False, {
            "api": "ds.from_dataframe",
            "levels": [["c", "a", "b"], ["foo"]],
            "codes": [[1, 2], [0, 0]],
            "values": [[10, 11], [20, 21]],
            "queries": [["a", "foo"], ["b", "foo"]],
        }),
        ("da.from_series: sorted middle level, permuted rows", False, {
            "api": "da.from_series",
            "levels": [["u"], ["k", "m"], ["z"]],
            "codes": [[0, 0], [1, 0], [0, 0]],
            "values": [[100], [200]],
            "queries": [["u", "k", "z"], ["u", "m", "z"]],
        }),
    ]


def expected(p):
    table = {}
    for row_number, row_values in enumerate(p["values"]):
        key = tuple(
            p["levels"][axis][p["codes"][axis][row_number]]
            for axis in range(len(p["levels"]))
        )
        table[key] = row_values
    api = p.get("api", "df.to_xarray")
    if api in ("s.to_xarray", "da.from_series"):
        return [table[tuple(query)][0] for query in p["queries"]]
    return [list(table[tuple(query)]) for query in p["queries"]]


def observed(p):
    import pandas as pd
    import xarray as xr

    api = p.get("api", "df.to_xarray")
    names = ["lev%d" % i for i in range(len(p["levels"]))]
    index = pd.MultiIndex(levels=p["levels"], codes=p["codes"], names=names)

    if api in ("s.to_xarray", "da.from_series"):
        series = pd.Series([row[0] for row in p["values"]], index=index)
        if api == "s.to_xarray":
            da = series.to_xarray()
        else:
            da = xr.DataArray.from_series(series)
        result = []
        for query in p["queries"]:
            selection = dict(zip(names, query))
            val = da.sel(selection).values.item()
            result.append(None if val != val else int(val))
        return result

    columns = ["C%d" % i for i in range(len(p["values"][0]))]
    frame = pd.DataFrame(p["values"], index=index, columns=columns)
    if api == "df.to_xarray":
        dataset = frame.to_xarray()
    else:
        dataset = xr.Dataset.from_dataframe(frame)

    result = []
    for query in p["queries"]:
        selection = dict(zip(names, query))
        row_out = []
        for column in columns:
            val = dataset[column].sel(selection).values.item()
            row_out.append(None if val != val else int(val))
        result.append(row_out)
    return result
