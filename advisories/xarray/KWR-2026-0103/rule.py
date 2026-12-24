import random


def sample(rng):
    fn = rng.choice(["xr.merge", "ds.merge", "combine_by_coords", "combine_nested"])
    compat = rng.choice(["minimal", "minimal", "override"])
    join = rng.choice(["outer", "inner", "left", "right", "exact"])
    non_dim_1d = rng.choice([False, True])
    n = rng.randint(2, 4)
    dim_vals = list(range(n))
    c1 = {"x": dim_vals}
    c2 = {"x": dim_vals}
    if non_dim_1d:
        v1 = [rng.randint(0, 3) for _ in range(n)]
        v2 = list(v1) if rng.random() < 0.4 else [rng.randint(0, 3) for _ in range(n)]
        if rng.random() < 0.85:
            c1["c"] = v1
        if rng.random() < 0.85:
            c2["c"] = v2
    else:
        for name in ("bar", "baz"):
            if rng.random() < 0.7:
                v1 = rng.choice([1, 2, 3, "a", "b"])
                c1[name] = v1
                if rng.random() < 0.75:
                    c2[name] = v1 if rng.random() < 0.4 else rng.choice([1, 2, 3, "a", "b"])
            elif rng.random() < 0.3:
                c2[name] = rng.choice([1, 2, 3])
    return {
        "fn": fn,
        "compat": compat,
        "join": join,
        "coords1": c1,
        "coords2": c2,
        "non_dim_1d": non_dim_1d,
    }


def applies(p):
    if p["compat"] != "minimal":
        return False
    c1, c2 = p["coords1"], p["coords2"]
    for name in set(c1) & set(c2):
        if name != "x" and c1[name] != c2[name]:
            return True
    return False


def workaround(p):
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
    ds1 = xr.Dataset(data_vars=dv1, coords=c1)
    ds2 = xr.Dataset(data_vars=dv2, coords=c2)
    shared = (set(ds1.coords) & set(ds2.coords)) - set(ds1.dims) - set(ds2.dims)
    drop = [k for k in shared if not ds1.coords[k].variable.equals(ds2.coords[k].variable)]
    if drop:
        ds1 = ds1.drop_vars(drop)
        ds2 = ds2.drop_vars(drop)
    fn, compat, join = p["fn"], p["compat"], p["join"]
    if fn == "xr.merge":
        merged = xr.merge([ds1, ds2], compat=compat, join=join)
    elif fn == "ds.merge":
        merged = ds1.merge(ds2, compat=compat, join=join)
    elif fn == "combine_by_coords":
        merged = xr.combine_by_coords([ds1, ds2], compat=compat, join=join)
    else:
        merged = xr.combine_nested([ds1, ds2], concat_dim=None, compat=compat, join=join)
    names = sorted(set(p["coords1"]) | set(p["coords2"]))
    return {
        "in_coords": {name: (name in merged.coords) for name in names},
        "len_data_vars": int(len(merged.data_vars)),
    }
