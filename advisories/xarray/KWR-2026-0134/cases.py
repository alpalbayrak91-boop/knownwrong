"""xarray groupby/resample sum and prod with flox return NaN for all-NaN groups."""


def cases():
    return [
        ("da groupby sum, all-NaN group", True, {
            "api": "da_groupby", "op": "sum", "dtype": "float64",
            "data": [None, 1.0, 1.0, None, 1.0, 1.0], "labels": [0, 1, 2, 0, 1, 2],
            "min_count": None, "skipna": None, "use_flox": True,
        }),
        ("ds groupby prod, all-NaN group", True, {
            "api": "ds_groupby", "op": "prod", "dtype": "float64",
            "data": [None, 2.0, None, 3.0], "labels": [0, 1, 0, 1],
            "min_count": None, "skipna": True, "use_flox": True,
        }),
        ("da groupby_bins sum, all-NaN bin", True, {
            "api": "da_groupby_bins", "op": "sum", "dtype": "float32",
            "data": [None, None, 2.0, 3.0], "labels": [0, 0, 1, 1],
            "min_count": None, "skipna": None, "use_flox": True,
        }),
        ("da resample prod, all-NaN window", True, {
            "api": "da_resample", "op": "prod", "dtype": "float64",
            "data": [None, None, 2.0, 3.0], "labels": [0, 0, 1, 1],
            "min_count": None, "skipna": None, "use_flox": True,
        }),
        ("ds resample sum, all-NaN window", True, {
            "api": "ds_resample", "op": "sum", "dtype": "float64",
            "data": [None, None, 2.0, 3.0], "labels": [0, 0, 1, 1],
            "min_count": None, "skipna": None, "use_flox": True,
        }),
        ("explicit min_count=0", False, {
            "api": "da_groupby", "op": "sum", "dtype": "float64",
            "data": [None, 1.0, 1.0, None, 1.0, 1.0], "labels": [0, 1, 2, 0, 1, 2],
            "min_count": 0, "skipna": None, "use_flox": True,
        }),
        ("no all-NaN group", False, {
            "api": "ds_groupby", "op": "prod", "dtype": "float64",
            "data": [1.0, 2.0, None, 3.0], "labels": [0, 1, 0, 1],
            "min_count": None, "skipna": None, "use_flox": True,
        }),
        ("skipna=False keeps NaN", False, {
            "api": "da_groupby", "op": "sum", "dtype": "float64",
            "data": [None, 1.0, None, 2.0], "labels": [0, 1, 0, 1],
            "min_count": None, "skipna": False, "use_flox": True,
        }),
        ("use_flox=False", False, {
            "api": "da_groupby", "op": "sum", "dtype": "float64",
            "data": [None, 1.0, None, 2.0], "labels": [0, 1, 0, 1],
            "min_count": None, "skipna": None, "use_flox": False,
        }),
    ]


def observed(p):
    import numpy as np
    import pandas as pd
    import xarray as xr

    dtype = getattr(np, p.get("dtype", "float64"))
    data = np.array([np.nan if v is None else v for v in p["data"]], dtype=dtype)
    api = p.get("api", "da_groupby")
    op = p.get("op", "sum")
    use_flox = p.get("use_flox", True)

    kwargs = {}
    if p["min_count"] is not None:
        kwargs["min_count"] = p["min_count"]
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


def expected(p):
    min_count = 0 if p["min_count"] is None else p["min_count"]
    skipna = True if p["skipna"] is None else p["skipna"]
    use_flox = p.get("use_flox", True)
    op = p.get("op", "sum")
    groups = {}
    for v, lab in zip(p["data"], p["labels"]):
        groups.setdefault(lab, []).append(v)
    out = []
    for lab in sorted(groups):
        raw = groups[lab]
        if not skipna and any(v is None for v in raw):
            out.append(float("nan"))
            continue
        vals = [v for v in raw if v is not None]
        if (skipna or use_flox) and len(vals) < min_count:
            out.append(float("nan"))
        elif op == "prod":
            acc = 1.0
            for v in vals:
                acc *= v
            out.append(float(acc))
        else:
            out.append(float(sum(vals)))
    return out
