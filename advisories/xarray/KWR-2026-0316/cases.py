"""Reverse-ordered MultiIndex entries make from_series(sparse=True) select wrong rows."""


def cases():
    return [
        ("reversed sparse grid, 3x4", True,
         {"shape": [3, 4], "sparse": True, "order": "reverse"}),
        ("reversed sparse grid, 4x4", True,
         {"shape": [4, 4], "sparse": True, "order": "reverse"}),
        ("reversed sparse grid, 5x3", True,
         {"shape": [5, 3], "sparse": True, "order": "reverse"}),
        ("ordered sparse grid, 3x4", False,
         {"shape": [3, 4], "sparse": True, "order": "ordered"}),
        ("ordered sparse grid, 4x4", False,
         {"shape": [4, 4], "sparse": True, "order": "ordered"}),
        ("dense conversion of reversed grid, 5x3", False,
         {"shape": [5, 3], "sparse": False, "order": "reverse"}),
    ]


def _series(p):
    import pandas as pd

    na, nb = p["shape"]
    # A complete grid avoids conflating this ordering bug with older defects
    # involving missing cells. Powers of two give distinct row and subset sums.
    pairs = [(a, b) for a in range(na) for b in range(nb)]
    if p["order"] == "reverse":
        pairs = pairs[::-1]
    index = pd.MultiIndex.from_tuples(pairs, names=["a", "b"])
    values = [float(2 ** (a * nb + b)) for a, b in pairs]
    return pd.Series(values, index=index, dtype="float64")


def observed(p):
    import xarray as xr

    da = xr.DataArray.from_series(_series(p), sparse=p["sparse"])
    totals = []
    # Check every row so a case cannot pass merely because one positional
    # selection happens to survive the incorrectly ordered sparse coordinates.
    for a in range(p["shape"][0]):
        value = da.isel(a=a).sum().data
        # Depending on the release, this scalar has numpy or sparse storage.
        # Explicit densification also works where automatic conversion is banned.
        if hasattr(value, "todense"):
            value = value.todense()
        if hasattr(value, "item"):
            value = value.item()
        totals.append(float(value))
    return totals


def expected(p):
    # The documentation says a MultiIndex "will be expanded into a tensor
    # product of one-dimensional coordinates". Thus row a contains exactly
    # 2**(a*nb+b) at column b, regardless of the original Series order.
    na, nb = p["shape"]
    return [
        float(sum(2 ** (a * nb + b) for b in range(nb)))
        for a in range(na)
    ]
