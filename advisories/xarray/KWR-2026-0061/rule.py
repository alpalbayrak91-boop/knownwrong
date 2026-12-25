"""Executable condition and workaround for KWR-2026-0061."""


def sample(rng):
    api = rng.choice(["da.transpose", "ds.transpose", "da.T"])
    ndim = rng.choice([1, 2, 3, 4])
    all_names = ["w", "k", "j", "i"]
    orig_dims = all_names[-ndim:]

    size_kind = rng.choice(["unequal", "equal", "partial", "with_one"])
    if size_kind == "equal":
        s = rng.randint(1, 5)
        sizes = dict((d, s) for d in orig_dims)
    elif size_kind == "partial" and ndim >= 3:
        s1 = rng.randint(2, 5)
        s2 = rng.choice([x for x in range(2, 6) if x != s1])
        sizes = dict((d, s1 if idx % 2 == 0 else s2) for idx, d in enumerate(orig_dims))
    elif size_kind == "with_one":
        vals = [1] + [rng.randint(2, 6) for _ in range(ndim - 1)]
        rng.shuffle(vals)
        sizes = dict(zip(orig_dims, vals))
    else:
        vals = rng.sample(range(1, 7), ndim)
        sizes = dict(zip(orig_dims, vals))

    if api == "da.T":
        order = list(orig_dims[::-1])
    else:
        order = list(orig_dims)
        if rng.random() < 0.75:
            rng.shuffle(order)

    return {
        "api": api,
        "orig_dims": orig_dims,
        "order": order,
        "sizes": sizes,
    }


def applies(p):
    orig = p["orig_dims"]
    new = orig[::-1] if p.get("api") == "da.T" else p["order"]
    sizes = p["sizes"]
    return [sizes[d] for d in new] != [sizes[d] for d in orig]


def workaround(p):
    import numpy as np
    import xarray as xr
    from xarray.indexes import CoordinateTransform, CoordinateTransformIndex

    orig_dims = p["orig_dims"]
    sizes = p["sizes"]
    coord_names = tuple("c%d" % i for i in range(len(orig_dims)))

    class Identity(CoordinateTransform):
        def forward(self, dim_positions):
            return dict(
                (name, dim_positions[dim])
                for name, dim in zip(self.coord_names, self.dims)
            )

        def reverse(self, coord_labels):
            return dict(
                (dim, coord_labels[name])
                for dim, name in zip(self.dims, self.coord_names)
            )

        def equals(self, other, *, exclude=None):
            return isinstance(other, Identity)

    transform = Identity(
        coord_names=coord_names,
        dim_size=dict((d, sizes[d]) for d in orig_dims),
    )
    shape = tuple(sizes[d] for d in transform.dims)
    data = xr.DataArray(
        np.zeros(shape),
        dims=transform.dims,
        coords=xr.Coordinates.from_xindex(CoordinateTransformIndex(transform)),
    )
    api = p.get("api", "da.transpose")
    if api == "da.T":
        out = data.T
    elif api == "ds.transpose":
        out = xr.Dataset({"v": data}).transpose(*p["order"])
    else:
        out = data.transpose(*p["order"])
    coord = out.coords["c0"]
    return [list(coord.dims), [out.sizes[d] for d in coord.dims]]
