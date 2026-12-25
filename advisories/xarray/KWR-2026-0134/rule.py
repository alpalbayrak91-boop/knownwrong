"""Executable condition and workaround for KWR-2026-0134."""


def sample(rng):
    api = rng.choice(["da_groupby", "ds_groupby", "da_groupby_bins", "da_resample", "ds_resample"])
    op = rng.choice(["sum", "prod"])
    dtype = rng.choice(["float64", "float32"])
    n_groups = rng.randint(2, 4)

    if api in ("da_resample", "ds_resample"):
        labels = [g for g in range(n_groups) for _ in range(2)]
    else:
        labels = list(range(n_groups)) + [rng.randrange(n_groups) for _ in range(rng.randint(2, 6))]
        rng.shuffle(labels)

    all_nan_group = rng.randrange(n_groups) if rng.random() < 0.75 else -1
    data = []
    for lab in labels:
        if lab == all_nan_group:
            data.append(None)
        elif rng.random() < 0.25:
            data.append(None)
        else:
            data.append(float(rng.choice([-3, -2, -1, 0, 1, 2, 3, 4])))

    min_count = rng.choice([None, None, None, 0, 1, 2])
    skipna = rng.choice([None, True, True, False])
    use_flox = rng.random() < 0.85

    return {
        "api": api,
        "op": op,
        "dtype": dtype,
        "data": data,
        "labels": labels,
        "min_count": min_count,
        "skipna": skipna,
        "use_flox": use_flox,
    }


def applies(p):
    if not p.get("use_flox", True):
        return False
    if p["min_count"] is not None:
        return False
    if p["skipna"] is False:
        return False
    groups = {}
    for v, lab in zip(p["data"], p["labels"]):
        groups.setdefault(lab, []).append(v)
    return any(all(v is None for v in vals) for vals in groups.values())


def workaround(p):
    import numpy as np
    import pandas as pd
    import xarray as xr

    dtype = getattr(np, p.get("dtype", "float64"))
    data = np.array([np.nan if v is None else v for v in p["data"]], dtype=dtype)
    api = p.get("api", "da_groupby")
    op = p.get("op", "sum")
    use_flox = p.get("use_flox", True)

    kwargs = {"min_count": 0 if p["min_count"] is None else p["min_count"]}
    if p["skipna"] is not None:
        kwargs["skipna"] = p["skipna"]

    with xr.set_options(use_flox=use_flox):
        if api == "da_groupby_bins":
            x = np.array([lab + 0.5 for lab in p["labels"]], dtype=float)
            da = xr.DataArray(data, dims="x", coords={"x": x})
            bins = list(range(min(p["labels"]), max(p["labels"]) + 2))
            res = getattr(da.groupby_bins("x", bins), op)(**kwargs)
        elif api == "da_resample":
            times = pd.date_range("2020-01-01", periods=len(data), freq="D")
            da = xr.DataArray(data, dims="t", coords={"t": times})
            res = getattr(da.resample(t="2D"), op)(**kwargs)
        elif api == "ds_resample":
            times = pd.date_range("2020-01-01", periods=len(data), freq="D")
            da = xr.DataArray(data, dims="t", coords={"t": times})
            res = getattr(xr.Dataset({"a": da}).resample(t="2D"), op)(**kwargs)["a"]
        elif api == "ds_groupby":
            da = xr.DataArray(data, dims="x", coords={"labels": ("x", np.array(p["labels"]))})
            res = getattr(xr.Dataset({"a": da}).groupby("labels"), op)(**kwargs)["a"]
        else:
            da = xr.DataArray(data, dims="x", coords={"labels": ("x", np.array(p["labels"]))})
            res = getattr(da.groupby("labels"), op)(**kwargs)
    return [float(v) for v in res.values]
