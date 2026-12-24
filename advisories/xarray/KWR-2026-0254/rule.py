"""Executable condition and workaround for KWR-2026-0254."""


def sample(rng):
    api = rng.choice(["da.mean", "ds.mean", "da.groups"])
    right = rng.choice([True, False])
    n_bins = rng.randint(2, 6)
    bins = [0]
    for _ in range(n_bins):
        bins.append(bins[-1] + rng.randint(2, 5))

    # Choose which bins are non-empty (at least 2 non-empty bins).
    non_empty_bins = sorted(rng.sample(range(n_bins), rng.randint(2, n_bins)))
    coords = []
    values = []
    base_val = 10.0
    for b_idx in non_empty_bins:
        lo, hi = bins[b_idx], bins[b_idx + 1]
        count = rng.randint(1, 2)
        for j in range(count):
            coords.append(lo + 0.5 + 0.25 * j)
            values.append(base_val + rng.randint(1, 3))
        base_val += 25.0

    label_kind = rng.choice(["str", "int", "float", "none"])
    if label_kind == "none":
        labels = None
    else:
        if label_kind == "str":
            pool = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"]
            labels = sorted(rng.sample(pool, n_bins))
        elif label_kind == "int":
            labels = sorted(rng.sample(range(1, 100), n_bins))
        else:
            labels = sorted([round(x + 0.5, 1) for x in rng.sample(range(1, 50), n_bins)])

        if rng.random() < 0.65:
            rng.shuffle(labels)

    return {
        "api": api,
        "coords": coords,
        "values": values,
        "bins": bins,
        "labels": labels,
        "right": right,
    }


def applies(p):
    labels = p["labels"]
    if labels is None:
        return False
    bins = p["bins"]
    right = p.get("right", True)
    non_empty = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if right:
            has_any = any(lo < x <= hi for x in p["coords"])
        else:
            has_any = any(lo <= x < hi for x in p["coords"])
        if has_any:
            non_empty.append(labels[i])
    return non_empty != sorted(non_empty)


def workaround(p):
    import xarray as xr

    api = p.get("api", "da.mean")
    right = p.get("right", True)
    coords = p["coords"]
    values = p["values"]
    bins = p["bins"]
    labels = p["labels"]

    interval_map = {}
    if labels is not None:
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            iv = "(%s, %s]" % (lo, hi) if right else "[%s, %s)" % (lo, hi)
            interval_map[iv] = str(labels[i])

    if api == "ds.mean":
        ds = xr.Dataset({"v": ("x", values)}, coords={"x": coords})
        res = ds.groupby_bins("x", bins, labels=None, right=right).mean()
        out = {}
        for k in res["x_bins"].values:
            val = float(res["v"].sel(x_bins=k).item())
            if val == val:
                key = interval_map.get(str(k), str(k))
                out[key] = round(val, 6)
        return out

    da = xr.DataArray(values, coords={"x": coords}, dims=["x"])
    gb = da.groupby_bins("x", bins, labels=None, right=right)
    if api == "da.groups":
        out = {}
        for k, idxs in gb.groups.items():
            key = interval_map.get(str(k), str(k))
            out[key] = [float(v) for v in da.isel(x=idxs).values]
        return out

    res = gb.mean()
    out = {}
    for k in res["x_bins"].values:
        val = float(res.sel(x_bins=k).item())
        if val == val:
            key = interval_map.get(str(k), str(k))
            out[key] = round(val, 6)
    return out
