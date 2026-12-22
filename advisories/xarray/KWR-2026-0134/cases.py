"""xarray groupby().sum() with flox returns NaN for all-NaN groups when min_count is None."""


def cases():
    return [
        ("all-NaN group, default min_count", True,
         {"data": [None, 1.0, 1.0, None, 1.0, 1.0], "labels": [1, 2, 3, 1, 2, 3],
          "min_count": None, "skipna": None}),
        ("all-NaN group, single label", True,
         {"data": [None, None, 2.0], "labels": [1, 1, 2],
          "min_count": None, "skipna": None}),
        ("all-NaN group, skipna=True", True,
         {"data": [None, 5.0, None, 5.0, 3.0, None], "labels": [1, 2, 3, 1, 2, 3],
          "min_count": None, "skipna": True}),
        ("explicit min_count=0", False,
         {"data": [None, 1.0, 1.0, None, 1.0, 1.0], "labels": [1, 2, 3, 1, 2, 3],
          "min_count": 0, "skipna": None}),
        ("no all-NaN group", False,
         {"data": [1.0, 1.0, 1.0, None, 1.0, 1.0], "labels": [1, 2, 3, 1, 2, 3],
          "min_count": None, "skipna": None}),
        ("skipna=False keeps NaN", False,
         {"data": [None, 1.0, 1.0, None, 1.0, 1.0], "labels": [1, 2, 3, 1, 2, 3],
          "min_count": None, "skipna": False}),
    ]


def observed(p):
    import numpy as np
    import xarray as xr

    data = np.array([np.nan if v is None else v for v in p["data"]], dtype=float)
    da = xr.DataArray(data, dims="x", coords={"labels": ("x", np.array(p["labels"]))})
    gb = da.groupby("labels")
    kwargs = {}
    if p["min_count"] is not None:
        kwargs["min_count"] = p["min_count"]
    if p["skipna"] is not None:
        kwargs["skipna"] = p["skipna"]
    res = gb.sum(**kwargs)
    return [float(v) for v in res.values]


def expected(p):
    # xarray's documented default for sum is min_count=0: "The required number of valid
    # values in order to perform an aggregation. ... Default is 0 for sum." With min_count=0
    # an all-NaN group sums to 0.0 (the identity element), not NaN. With min_count=k>0 a
    # group with fewer than k valid values is NaN. With skipna=False any NaN in the group
    # makes the sum NaN.
    min_count = 0 if p["min_count"] is None else p["min_count"]
    skipna = True if p["skipna"] is None else p["skipna"]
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
        if len(vals) < min_count:
            out.append(float("nan"))
        else:
            out.append(float(sum(vals)))
    return out
