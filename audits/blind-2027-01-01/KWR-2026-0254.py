def applies(p):
    labels = p.get('labels')
    if labels is None:
        return False
    bins = p['bins']
    coords = p['coords']
    right = p.get('right', True)
    non_empty_labels = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        has_item = any((lo < c <= hi) if right else (lo <= c < hi) for c in coords)
        if has_item:
            non_empty_labels.append(labels[i])
    return non_empty_labels != sorted(non_empty_labels)


def workaround(p):
    import xarray as xr

    api, right, coords, values = p.get('api', 'da.mean'), p.get('right', True), p['coords'], p['values']
    bins = p['bins']
    labels = p['labels']
    if labels is not None:
        label_map = {
            ('(%s, %s]' % (bins[i], bins[i + 1]) if right else '[%s, %s)' % (bins[i], bins[i + 1])): str(labels[i])
            for i in range(len(bins) - 1)
        }
    else:
        label_map = None

    def map_label(k):
        s = str(k)
        return label_map.get(s, s) if label_map is not None else s

    if api == 'ds.mean':
        ds = xr.Dataset({'v': ('x', values)}, coords={'x': coords})
        res = ds.groupby_bins('x', bins, labels=None, right=right).mean()
        return {
            map_label(k): round(float(res['v'].sel(x_bins=k).item()), 6)
            for k in res['x_bins'].values
            if float(res['v'].sel(x_bins=k).item()) == float(res['v'].sel(x_bins=k).item())
        }
    da = xr.DataArray(values, coords={'x': coords}, dims=['x'])
    gb = da.groupby_bins('x', bins, labels=None, right=right)
    if api == 'da.groups':
        return {map_label(k): [float(v) for v in da.isel(x=idxs).values] for k, idxs in gb.groups.items()}
    res = gb.mean()
    return {
        map_label(k): round(float(res.sel(x_bins=k).item()), 6)
        for k in res['x_bins'].values
        if float(res.sel(x_bins=k).item()) == float(res.sel(x_bins=k).item())
    }
