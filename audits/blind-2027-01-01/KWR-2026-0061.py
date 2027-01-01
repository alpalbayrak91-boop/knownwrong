def applies(p):
    orig_dims = list(p['orig_dims'])
    sizes = p['sizes']
    api = p.get('api', 'da.transpose')
    new_dims = orig_dims[::-1] if api == 'da.T' else list(p['order'])
    orig_shape = tuple(sizes[d] for d in orig_dims)
    new_shape = tuple(sizes[d] for d in new_dims)
    return orig_shape != new_shape


def workaround(p):
    import numpy as np
    import xarray as xr
    from xarray.indexes import CoordinateTransform, CoordinateTransformIndex

    orig_dims = p['orig_dims']
    sizes = p['sizes']
    coord_names = tuple('c%d' % i for i in range(len(orig_dims)))

    class Identity(CoordinateTransform):

        def forward(self, dim_positions):
            return {name: dim_positions[dim] for name, dim in zip(self.coord_names, self.dims)}

        def reverse(self, coord_labels):
            return {dim: coord_labels[name] for dim, name in zip(self.dims, self.coord_names)}

        def equals(self, other, *, exclude=None):
            return isinstance(other, Identity)

    transform = Identity(coord_names=coord_names, dim_size={d: sizes[d] for d in orig_dims})
    data = xr.DataArray(
        np.zeros(tuple(sizes[d] for d in transform.dims)),
        dims=transform.dims,
        coords=xr.Coordinates.from_xindex(CoordinateTransformIndex(transform)),
    )
    api = p.get('api', 'da.transpose')
    out = data.T if api == 'da.T' else xr.Dataset({'v': data}).transpose(*p['order']) if api == 'ds.transpose' else data.transpose(*p['order'])
    coord = out.coords['c0']
    shape = tuple(out.sizes[d] for d in coord.dims)
    return [list(coord.dims), list(shape)]
