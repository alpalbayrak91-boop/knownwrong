import math


def _make_coords(raw, non_dim_1d):
    out, dim_name = {}, None
    for k, v in raw.items():
        if isinstance(v, list) and dim_name is None:
            dim_name, out[k] = k, v
        elif isinstance(v, list) and non_dim_1d and (dim_name is not None):
            out[k] = (dim_name, v)
        else:
            out[k] = v
    return out, dim_name


def _scalar_eq(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def applies(p):
    if p.get('compat') != 'minimal':
        return False
    non_dim_1d = bool(p.get('non_dim_1d'))
    c1, d1 = _make_coords(p['coords1'], non_dim_1d)
    c2, d2 = _make_coords(p['coords2'], non_dim_1d)
    shared = [k for k in set(c1) & set(c2) if k != d1 and k != d2]
    if not shared:
        return False
    join = p['join']
    for k in shared:
        v1, v2 = c1[k], c2[k]
        is_1d_1 = isinstance(v1, tuple)
        is_1d_2 = isinstance(v2, tuple)
        if not is_1d_1 and not is_1d_2:
            if not _scalar_eq(v1, v2):
                return True
        elif is_1d_1 and is_1d_2 and v1[0] == v2[0]:
            idx1 = c1[v1[0]]
            idx2 = c2[v2[0]]
            if join == 'outer':
                aligned_idx = sorted(set(idx1) | set(idx2))
            elif join == 'inner':
                aligned_idx = sorted(set(idx1) & set(idx2))
            elif join == 'left':
                aligned_idx = list(idx1)
            elif join == 'right':
                aligned_idx = list(idx2)
            elif join == 'exact':
                if idx1 != idx2:
                    return False
                aligned_idx = list(idx1)
            else:
                aligned_idx = sorted(set(idx1) | set(idx2))
            m1 = dict(zip(idx1, v1[1]))
            m2 = dict(zip(idx2, v2[1]))
            for x in aligned_idx:
                in1, in2 = x in m1, x in m2
                if in1 != in2:
                    return True
                if in1 and not _scalar_eq(m1[x], m2[x]):
                    return True
        else:
            vals1 = v1[1] if is_1d_1 else [v1]
            vals2 = v2[1] if is_1d_2 else [v2]
            if any(not _scalar_eq(a, b) for a in vals1 for b in vals2):
                return True
    return False


def workaround(p):
    import xarray as xr

    def make_coords(raw):
        out, dim_name = {}, None
        for k, v in raw.items():
            if isinstance(v, list) and dim_name is None:
                dim_name, out[k] = k, v
            elif isinstance(v, list) and p.get('non_dim_1d') and (dim_name is not None):
                out[k] = (dim_name, v)
            else:
                out[k] = v
        return out, dim_name

    c1, d1 = make_coords(p['coords1'])
    c2, d2 = make_coords(p['coords2'])
    dv1 = {'a': (d1, [1] * len(c1[d1]))} if d1 else {'a': 1}
    dv2 = {'b': (d2, [2] * len(c2[d2]))} if d2 else {'b': 2}
    ds1 = xr.Dataset(data_vars=dv1, coords=c1)
    ds2 = xr.Dataset(data_vars=dv2, coords=c2)
    join = p['join']
    compat = p['compat']
    fn = p['fn']
    a1, a2 = xr.align(ds1, ds2, join=join, copy=False)
    shared_non_dim = [
        k for k in set(a1.coords) & set(a2.coords)
        if k not in a1.dims and k not in a2.dims
    ]
    to_drop = [k for k in shared_non_dim if not a1.coords[k].equals(a2.coords[k])]
    if compat == 'minimal' and to_drop:
        ds1 = ds1.drop_vars(to_drop)
        ds2 = ds2.drop_vars(to_drop)
    if fn == 'xr.merge':
        merged = xr.merge([ds1, ds2], compat=compat, join=join)
    elif fn == 'ds.merge':
        merged = ds1.merge(ds2, compat=compat, join=join)
    elif fn == 'combine_by_coords':
        merged = xr.combine_by_coords([ds1, ds2], compat=compat, join=join)
    else:
        merged = xr.combine_nested([ds1, ds2], concat_dim=None, compat=compat, join=join)
    names = sorted(set(p['coords1']) | set(p['coords2']))
    return {'in_coords': {name: name in merged.coords for name in names}, 'len_data_vars': int(len(merged.data_vars))}
