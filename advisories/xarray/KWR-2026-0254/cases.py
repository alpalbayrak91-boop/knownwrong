"""groupby_bins must keep explicit labels aligned with bins, not sort them."""


def cases():
    return [
        ("da.groups: unsorted string labels", True, {
            "api": "da.groups",
            "coords": [0.5, 1.5, 2.5, 3.5, 4.5],
            "values": [10.0, 20.0, 30.0, 40.0, 50.0],
            "bins": [0, 1, 2, 3, 4, 5],
            "labels": ["one", "two", "three", "four", "five"],
            "right": True,
        }),
        ("da.mean: unsorted int labels", True, {
            "api": "da.mean",
            "coords": [0.5, 1.5, 2.5, 3.5, 4.5],
            "values": [10.0, 20.0, 30.0, 40.0, 50.0],
            "bins": [0, 1, 2, 3, 4, 5],
            "labels": [50, 40, 30, 20, 10],
            "right": True,
        }),
        ("ds.mean: unsorted float labels with right=False", True, {
            "api": "ds.mean",
            "coords": [0.5, 1.5, 2.5],
            "values": [10.0, 20.0, 30.0],
            "bins": [0, 1, 2, 3],
            "labels": [3.5, 1.5, 2.5],
            "right": False,
        }),
        ("da.mean: non-empty bins unsorted with empty bin", True, {
            "api": "da.mean",
            "coords": [0.5, 1.5, 3.5],
            "values": [10.0, 20.0, 40.0],
            "bins": [0, 1, 2, 3, 4],
            "labels": ["c", "a", "z", "b"],
            "right": True,
        }),
        ("da.mean: sorted string labels", False, {
            "api": "da.mean",
            "coords": [0.5, 1.5, 2.5, 3.5, 4.5],
            "values": [10.0, 20.0, 30.0, 40.0, 50.0],
            "bins": [0, 1, 2, 3, 4, 5],
            "labels": ["a", "b", "c", "d", "e"],
            "right": True,
        }),
        ("da.mean: empty bin unsorted but non-empty bins sorted", False, {
            "api": "da.mean",
            "coords": [0.5, 1.5, 3.5],
            "values": [10.0, 20.0, 40.0],
            "bins": [0, 1, 2, 3, 4],
            "labels": ["a", "b", "z", "c"],
            "right": True,
        }),
        ("ds.mean: sorted numeric labels", False, {
            "api": "ds.mean",
            "coords": [0.5, 1.5, 2.5],
            "values": [10.0, 20.0, 30.0],
            "bins": [0, 1, 2, 3],
            "labels": [10, 20, 30],
            "right": True,
        }),
        ("da.groups: default interval labels (labels=None)", False, {
            "api": "da.groups",
            "coords": [0.5, 1.5, 2.5],
            "values": [10.0, 20.0, 30.0],
            "bins": [0, 1, 2, 3],
            "labels": None,
            "right": True,
        }),
    ]


def expected(p):
    bins = p["bins"]
    labels = p["labels"]
    right = p.get("right", True)
    api = p.get("api", "da.mean")
    coords = p["coords"]
    values = p["values"]

    out = {}
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if labels is None:
            if right:
                key = "(%s, %s]" % (lo, hi)
            else:
                key = "[%s, %s)" % (lo, hi)
        else:
            key = str(labels[i])
        in_bin = []
        for x, v in zip(coords, values):
            if (lo < x <= hi) if right else (lo <= x < hi):
                in_bin.append(float(v))
        if in_bin:
            if api == "da.groups":
                out[key] = in_bin
            else:
                out[key] = round(sum(in_bin) / len(in_bin), 6)
    return out


def observed(p):
    import xarray as xr

    api = p.get("api", "da.mean")
    right = p.get("right", True)
    coords = p["coords"]
    values = p["values"]

    if api == "ds.mean":
        ds = xr.Dataset({"v": ("x", values)}, coords={"x": coords})
        res = ds.groupby_bins("x", p["bins"], labels=p["labels"], right=right).mean()
        out = {}
        for k in res["x_bins"].values:
            val = float(res["v"].sel(x_bins=k).item())
            if val == val:
                out[str(k)] = round(val, 6)
        return out

    da = xr.DataArray(values, coords={"x": coords}, dims=["x"])
    gb = da.groupby_bins("x", p["bins"], labels=p["labels"], right=right)
    if api == "da.groups":
        out = {}
        for k, idxs in gb.groups.items():
            out[str(k)] = [float(v) for v in da.isel(x=idxs).values]
        return out

    res = gb.mean()
    out = {}
    for k in res["x_bins"].values:
        val = float(res.sel(x_bins=k).item())
        if val == val:
            out[str(k)] = round(val, 6)
    return out
