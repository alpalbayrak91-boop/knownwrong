"""Condition, sampler, and workaround for KWR-2026-0103."""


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


def sample(rng):
    fn = rng.choice(["xr.merge", "ds.merge", "combine_by_coords", "combine_nested"])
    join = rng.choice(["outer", "inner", "left", "right", "exact"])
    non_dim_1d = rng.choice([False, True])
    mode = rng.randint(0, 9)
    start = rng.randint(0, 6)
    klen = rng.randint(2, 4)
    base_x = list(range(start, start + klen))

    if mode in (0, 1, 2):
        compat = "minimal"
        if non_dim_1d:
            v1 = [rng.randint(0, 20) for _ in range(klen)]
            v2 = list(v1)
            idx = rng.randint(0, klen - 1)
            v2[idx] = v1[idx] + rng.randint(1, 10)
            c1 = {"x": base_x, "c": v1}
            c2 = {"x": list(base_x), "c": v2}
        else:
            s1 = rng.randint(0, 40)
            s2 = s1 + rng.randint(1, 10)
            c1 = {"x": base_x, "bar": s1}
            c2 = {"x": list(base_x), "bar": s2}
            if mode == 2:
                t1 = rng.choice(["north", "south"])
                t2 = "east" if t1 == "north" else "west"
                c1["baz"] = t1
                c2["baz"] = t2
    elif mode in (3, 4) and join != "exact":
        compat = rng.choice(["minimal", "override"])
        x1 = [start, start + 1]
        x2 = [start + 1, start + 2]
        if non_dim_1d:
            shared_val = rng.randint(10, 40)
            if rng.random() < 0.5:
                c1 = {"x": x1, "c": [shared_val - 5, shared_val]}
                c2 = {"x": x2, "c": [shared_val, shared_val + 5]}
            else:
                c1 = {"x": x1, "c": [shared_val - 5, shared_val]}
                c2 = {"x": x2, "c": [shared_val + 1, shared_val + 5]}
        else:
            s = rng.randint(1, 40)
            c1 = {"x": x1, "tag": s}
            c2 = {"x": x2, "tag": s if rng.random() < 0.35 else s + 7}
    elif mode == 5 and fn == "combine_by_coords":
        compat = "minimal"
        join = "outer"
        non_dim_1d = False
        x1 = [start, start + 1]
        x2 = [start + 2, start + 3]
        s = rng.randint(1, 50)
        c1 = {"x": x1, "tag": s}
        c2 = {"x": x2, "tag": s + rng.randint(1, 9)}
    else:
        sub = rng.randint(0, 2)
        non_dim_1d = False if sub != 1 else non_dim_1d
        if sub == 0:
            compat = "override"
            s = rng.randint(1, 50)
            c1 = {"x": base_x, "bar": s}
            c2 = {"x": list(base_x), "bar": s + rng.randint(1, 9)}
        elif sub == 1:
            compat = rng.choice(["minimal", "no_conflicts"])
            if non_dim_1d:
                vals = [rng.randint(0, 15) for _ in range(klen)]
                c1 = {"x": base_x, "c": vals}
                c2 = {"x": list(base_x), "c": list(vals)}
            else:
                s = rng.randint(1, 50)
                c1 = {"x": base_x, "bar": s}
                c2 = {"x": list(base_x), "bar": s}
        else:
            compat = rng.choice(["minimal", "no_conflicts"])
            non_dim_1d = False
            s = rng.randint(1, 50)
            c1 = {"x": base_x, "bar": s}
            c2 = {"x": list(base_x)}

    return {
        "fn": fn,
        "join": join,
        "compat": compat,
        "coords1": c1,
        "coords2": c2,
        "non_dim_1d": non_dim_1d,
    }


def applies(p):
    if p["compat"] != "minimal":
        return False
    c1, c2 = p["coords1"], p["coords2"]
    dname = _dim_name(c1) or _dim_name(c2)
    for name in set(c1) & set(c2):
        if name == dname:
            continue
        if not _coords_equal_after_align(name, c1, c2, dname, p["join"], p.get("non_dim_1d", False)):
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
    fn, compat, join = p["fn"], p["compat"], p["join"]

    ds1_al, ds2_al = xr.align(ds1, ds2, join=join, copy=False)
    shared = (set(ds1_al.coords) & set(ds2_al.coords)) - set(ds1_al.dims) - set(ds2_al.dims)
    drop = [k for k in shared if not ds1_al.coords[k].variable.equals(ds2_al.coords[k].variable)]
    if drop:
        ds1 = ds1.drop_vars(drop)
        ds2 = ds2.drop_vars(drop)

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
