"""Unordered MultiIndex entries make from_series(sparse=True) return wrong selections."""


def cases():
    return [
        ("reversed sparse entries, 3x4 grid", True,
         {"shape": [3, 4], "key": 1, "sparse": True, "order": "reverse"}),
        ("reversed sparse entries, 4x4 grid", True,
         {"shape": [4, 4], "key": 2, "sparse": True, "order": "reverse"}),
        ("reversed sparse entries, 5x3 grid", True,
         {"shape": [5, 3], "key": 2, "sparse": True, "order": "reverse"}),
        ("ordered sparse entries, 3x4 grid", False,
         {"shape": [3, 4], "key": 1, "sparse": True, "order": "ordered"}),
        ("ordered sparse entries, 4x4 grid", False,
         {"shape": [4, 4], "key": 2, "sparse": True, "order": "ordered"}),
        ("dense conversion, reversed 5x3 grid", False,
         {"shape": [5, 3], "key": 2, "sparse": False, "order": "reverse"}),
    ]


def _series(p):
    import pandas as pd

    na, nb = p["shape"]
    # Omit some cells to resemble the sampled Series in the report.
    pairs = [
        (a, b)
        for a in range(na)
        for b in range(nb)
        if (a + b) % 4 != 3
    ]
    if p["order"] == "reverse":
        pairs = pairs[::-1]
    index = pd.MultiIndex.from_tuples(pairs, names=["a", "b"])
    # Powers of two give every possible subset of cells a different sum.
    values = [2 ** (a * nb + b) for a, b in pairs]
    return pd.Series(values, index=index)


def observed(p):
    import sparse
    import xarray as xr

    da = xr.DataArray.from_series(_series(p), sparse=p["sparse"])
    total = da.isel(a=p["key"]).sum().data
    # The scalar can have numpy or sparse storage. Reshape it before explicitly
    # densifying so both storage types follow the same public sparse API path.
    dense_total = sparse.as_coo(total.reshape((1,))).todense()
    return float(dense_total[0])


def expected(p):
    # The documentation says a MultiIndex "will be expanded into a tensor
    # product of one-dimensional coordinates (filling in missing values with
    # NaN)". Thus isel(a=key) selects every present cell in that row, regardless
    # of the original Series order, and sum adds exactly those cell values.
    nb = p["shape"][1]
    a = p["key"]
    return float(sum(
        2 ** (a * nb + b)
        for b in range(nb)
        if (a + b) % 4 != 3
    ))
