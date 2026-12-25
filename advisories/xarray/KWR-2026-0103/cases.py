"""xarray merge/combine with compat='minimal' leaves dropped non-dimension coordinates in coords."""


def cases():
    return [
        ("xr.merge conflicting scalar coord", True,
         {"fn": "xr.merge", "join": "outer", "compat": "minimal",
          "coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3], "bar": 5},
          "non_dim_1d": False}),
        ("ds.merge conflicting 1D non-dim coord", True,
         {"fn": "ds.merge", "join": "inner", "compat": "minimal",
          "coords1": {"x": [0, 1], "c": [10, 20]},
          "coords2": {"x": [0, 1], "c": [10, 99]},
          "non_dim_1d": True}),
        ("combine_by_coords conflicting scalar coord across adjacent tiles", True,
         {"fn": "combine_by_coords", "join": "outer", "compat": "minimal",
          "coords1": {"x": [0, 1], "tag": 1},
          "coords2": {"x": [2, 3], "tag": 2},
          "non_dim_1d": False}),
        ("equal scalar coord is kept", False,
         {"fn": "xr.merge", "join": "outer", "compat": "minimal",
          "coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3], "bar": 4},
          "non_dim_1d": False}),
        ("partially overlapping 1D non-dim coord equal on inner overlap is kept", False,
         {"fn": "xr.merge", "join": "inner", "compat": "minimal",
          "coords1": {"x": [0, 1], "c": [15, 20]},
          "coords2": {"x": [1, 2], "c": [20, 25]},
          "non_dim_1d": True}),
        ("compat='override' keeps conflicting coord", False,
         {"fn": "ds.merge", "join": "outer", "compat": "override",
          "coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3], "bar": 5},
          "non_dim_1d": False}),
        ("coord present in only one input is kept", False,
         {"fn": "combine_nested", "join": "outer", "compat": "minimal",
          "coords1": {"foo": [1, 2, 3], "bar": 4},
          "coords2": {"foo": [1, 2, 3]},
          "non_dim_1d": False}),
    ]


def _dim_name(raw):
    for k, v in raw.items():
        if isinstance(v, list):
            return k
    return None


def _aligned_dim(x1, x2, join):
    if join == "outer":
        return sorted(set(x1) | set(x2))
    if join == "inner":
        s2 = set(x2)
        return [v for v in x1 if v in s2]
    if join == "left":
        return list(x1)
    if join == "right":
        return list(x2)
    return list(x1)


def _coords_equal_after_align(name, c1, c2, dname, join, non_dim_1d):
    v1, v2 = c1[name], c2[name]
    if non_dim_1d and dname is not None and isinstance(v1, list) and isinstance(v2, list):
        x1, x2 = c1[dname], c2[dname]
        xa = _aligned_dim(x1, x2, join)
        m1 = {x: val for x, val in zip(x1, v1)}
        m2 = {x: val for x, val in zip(x2, v2)}
        return all(m1.get(x) == m2.get(x) for x in xa)
    return v1 == v2


def _build_datasets(p):
    import xarray as xr

    def make_coords(raw):
        out = {}
        dim_name = None
        for k, v in raw.items():
            if isinstance(v, list) and dim_name is None:
                dim_name = k
                out[k] = v
            elif isinstance(v, list) and p.get("non_dim_1d") and dim_name is not None:
                out[k] = (dim_name, v)
            else:
                out[k] = v
        return out, dim_name

    c1, d1 = make_coords(p["coords1"])
    c2, d2 = make_coords(p["coords2"])
    dv1 = {"a": (d1, [1] * len(c1[d1]))} if d1 else {"a": 1}
    dv2 = {"b": (d2, [2] * len(c2[d2]))} if d2 else {"b": 2}
    return xr.Dataset(data_vars=dv1, coords=c1), xr.Dataset(data_vars=dv2, coords=c2)


def _run_fn(fn, ds1, ds2, compat, join):
    import xarray as xr

    if fn == "xr.merge":
        return xr.merge([ds1, ds2], compat=compat, join=join)
    if fn == "ds.merge":
        return ds1.merge(ds2, compat=compat, join=join)
    if fn == "combine_by_coords":
        return xr.combine_by_coords([ds1, ds2], compat=compat, join=join)
    if fn == "combine_nested":
        return xr.combine_nested([ds1, ds2], concat_dim=None, compat=compat, join=join)
    raise ValueError(fn)


def observed(p):
    ds1, ds2 = _build_datasets(p)
    merged = _run_fn(p["fn"], ds1, ds2, p["compat"], p["join"])
    names = sorted(set(p["coords1"]) | set(p["coords2"]))
    return {
        "in_coords": {name: (name in merged.coords) for name in names},
        "len_data_vars": int(len(merged.data_vars)),
    }


def expected(p):
    c1, c2 = p["coords1"], p["coords2"]
    dname = _dim_name(c1) or _dim_name(c2)
    in_coords = {}
    for name in sorted(set(c1) | set(c2)):
        if name == dname:
            survives = True
        elif name not in c1 or name not in c2:
            survives = True
        elif _coords_equal_after_align(name, c1, c2, dname, p["join"], p.get("non_dim_1d", False)):
            survives = True
        else:
            survives = p["compat"] == "override"
        in_coords[name] = survives
    return {"in_coords": in_coords, "len_data_vars": 2}
